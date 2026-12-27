import asyncio
import logging
import uuid

from fastapi import APIRouter, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from permrag.api.deps import AdminUser, DbSession, PermissionServiceDep
from permrag.api.schemas import (
    DepartmentCreate,
    DepartmentResponse,
    DocumentResponse,
    MembershipRequest,
    MembershipResponse,
    MessageResponse,
    UserCreate,
    UserResponse,
)
from permrag.db.models import Department, Document, User, UserDepartment
from permrag.exceptions import ConflictError, NotFoundError
from permrag.security.passwords import hash_password

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

# --- departments -------------------------------------------------------------

@router.post(
    "/departments",
    response_model=DepartmentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_department(
    payload: DepartmentCreate,
    session: DbSession,
    _: AdminUser,
) -> Department:
    existing = await session.execute(select(Department).where(Department.slug == payload.slug))
    if existing.scalar_one_or_none() is not None:
        raise ConflictError(f"Department '{payload.slug}' already exists")

    department = Department(
        slug=payload.slug,
        name=payload.name,
        description=payload.description,
    )
    session.add(department)
    try:
        await session.flush()
    except IntegrityError as exc:
        # A concurrent request created the same slug after the check above.
        raise ConflictError(f"Department '{payload.slug}' already exists") from exc

    logger.info("department created", extra={"department_id": str(department.id)})
    return department

@router.get("/documents", response_model=list[DocumentResponse])
async def list_all_documents(session: DbSession, _: AdminUser) -> list[Document]:
    """Every live document, for managing access.

    Unlike GET /documents this does not depend on the admin's own permissions:
    an admin must be able to share a document they cannot read themselves.
    Titles and ids only -- content is still reached through retrieval alone.
    """
    result = await session.execute(
        select(Document).where(Document.status != "deleted").order_by(Document.title)
    )
    return list(result.scalars().all())


@router.get("/departments", response_model=list[DepartmentResponse])
async def list_departments(session: DbSession, _: AdminUser) -> list[Department]:
    result = await session.execute(select(Department).order_by(Department.name))
    return list(result.scalars().all())

# --- users -------------------------------------------------------------------
@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def create_user(
    payload: UserCreate,
    session: DbSession,
    _: AdminUser,
) -> User:
    """Provision an account. Department membership is granted separately."""
    email = payload.email.lower()
    existing = await session.execute(select(User).where(User.email == email))
    if existing.scalar_one_or_none() is not None:
        raise ConflictError(f"User '{email}' already exists")

    user = User(
        email=email,
        full_name=payload.full_name,
        # bcrypt is deliberately slow CPU work: keep it off the event loop.
        hashed_password=await asyncio.to_thread(hash_password, payload.password),
        is_admin=payload.is_admin,
        is_active=True,
    )
    session.add(user)
    try:
        await session.flush()
    except IntegrityError as exc:
        # A concurrent request created the same email after the check above.
        raise ConflictError(f"User '{email}' already exists") from exc

    logger.info("user provisioned", extra={"user_id": str(user.id)})
    return user

@router.get("/users", response_model=list[UserResponse])
async def list_users(session: DbSession, _: AdminUser) -> list[User]:
    result = await session.execute(select(User).order_by(User.email))
    return list(result.scalars().all())


@router.post("/users/{user_id}/deactivate", response_model=MessageResponse)
async def deactivate_user(
    user_id: uuid.UUID,
    session: DbSession,
    admin: AdminUser,
    permissions: PermissionServiceDep,
) -> MessageResponse:
    """Disable an account and strip every relationship it holds.

    Deactivating the row alone would leave the SpiceDB edges intact, so the
    account would still appear in access listings and would regain everything
    if reactivated. Both are removed together.

    Admins cannot deactivate themselves: there is no reactivation endpoint, so
    the last admin doing so would leave nobody able to manage the system.
    """
    if user_id == admin.id:
        raise ConflictError("You cannot deactivate your own account; ask another admin")

    result = await session.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None:
        raise NotFoundError(f"User {user_id} not found")

    await permissions.purge_user_relationships(user_id=user_id, actor_id=admin.id)
    user.is_active = False
    await session.flush()

    logger.info("user deactivated", extra={"user_id": str(user_id)})
    return MessageResponse(message="User deactivated and all access revoked")

# --- membership --------------------------------------------------------------


@router.post("/memberships", response_model=MembershipResponse)
async def add_membership(
    payload: MembershipRequest,
    admin: AdminUser,
    permissions: PermissionServiceDep,
) -> MembershipResponse:
    """Grant membership or change its role.

    404 if the user or department is missing, 409 if the user is deactivated
    (checked by the service).
    """
    token = await permissions.add_user_to_department(
        user_id=payload.user_id,
        department_id=payload.department_id,
        actor_id=admin.id,
        is_manager=payload.is_manager,
    )
    return MembershipResponse(
        user_id=payload.user_id,
        department_id=payload.department_id,
        is_manager=payload.is_manager,
        zed_token=token,
    )
    
@router.delete("/memberships", response_model=MessageResponse)
async def remove_membership(
    user_id: uuid.UUID,
    department_id: uuid.UUID,
    admin: AdminUser,
    permissions: PermissionServiceDep,
) -> MessageResponse:
    await permissions.remove_user_from_department(
        user_id=user_id, department_id=department_id, actor_id=admin.id
    )
    return MessageResponse(message="Membership revoked")

@router.get("/departments/{department_id}/members", response_model=list[UserResponse])
async def list_department_members(
    department_id: uuid.UUID,
    session: DbSession,
    _: AdminUser,
) -> list[User]:
    """Read from the Postgres mirror.

    This is a listing convenience only. Access decisions never read this table.
    """
    result = await session.execute(
        select(User)
        .join(UserDepartment, UserDepartment.user_id == User.id)
        .where(UserDepartment.department_id == department_id)
        .order_by(User.email)
    )
    return list(result.scalars().all())
