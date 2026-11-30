"""Workspace-scoped users and groups."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Iterable

from vaultdocs.errors import ConflictError, NotFoundError, ValidationError


@dataclass(frozen=True, slots=True)
class User:
    """A user record scoped to exactly one workspace."""

    user_id: str
    workspace_id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class Group:
    """A named set of users inside a workspace."""

    group_id: str
    workspace_id: str
    name: str


@dataclass(frozen=True, slots=True)
class UserContext:
    """Identity claims supplied by a trusted caller for one operation."""

    user_id: str
    workspace_id: str
    group_ids: frozenset[str] = frozenset()
    is_workspace_admin: bool = False


class GroupDirectory:
    """Thread-safe workspace identity directory."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._users: dict[tuple[str, str], User] = {}
        self._groups: dict[tuple[str, str], Group] = {}
        self._members: dict[tuple[str, str], set[str]] = {}

    def add_user(self, user: User) -> User:
        self._require_id(user.user_id, "user_id")
        self._require_id(user.workspace_id, "workspace_id")
        if not isinstance(user.display_name, str) or not user.display_name.strip():
            raise ValidationError("display_name must not be empty")
        key = (user.workspace_id, user.user_id)
        with self._lock:
            existing = self._users.get(key)
            if existing is not None and existing != user:
                raise ConflictError(f"user {user.user_id!r} already exists")
            self._users[key] = user
            return user

    def add_group(self, group: Group) -> Group:
        self._require_id(group.group_id, "group_id")
        self._require_id(group.workspace_id, "workspace_id")
        if not isinstance(group.name, str) or not group.name.strip():
            raise ValidationError("group name must not be empty")
        key = (group.workspace_id, group.group_id)
        with self._lock:
            existing = self._groups.get(key)
            if existing is not None and existing != group:
                raise ConflictError(f"group {group.group_id!r} already exists")
            self._groups[key] = group
            self._members.setdefault(key, set())
            return group

    def add_member(self, workspace_id: str, group_id: str, user_id: str) -> bool:
        key = (workspace_id, group_id)
        user_key = (workspace_id, user_id)
        with self._lock:
            if key not in self._groups:
                raise NotFoundError(f"group {group_id!r} was not found")
            if user_key not in self._users:
                raise NotFoundError(f"user {user_id!r} was not found")
            members = self._members[key]
            was_added = user_id not in members
            members.add(user_id)
            return was_added

    def remove_member(self, workspace_id: str, group_id: str, user_id: str) -> bool:
        key = (workspace_id, group_id)
        with self._lock:
            if key not in self._groups:
                raise NotFoundError(f"group {group_id!r} was not found")
            members = self._members[key]
            if user_id not in members:
                return False
            members.remove(user_id)
            return True

    def get_user(self, workspace_id: str, user_id: str) -> User:
        with self._lock:
            user = self._users.get((workspace_id, user_id))
            if user is None:
                raise NotFoundError(f"user {user_id!r} was not found")
            return user

    def get_group(self, workspace_id: str, group_id: str) -> Group:
        with self._lock:
            group = self._groups.get((workspace_id, group_id))
            if group is None:
                raise NotFoundError(f"group {group_id!r} was not found")
            return group

    def groups_for(self, workspace_id: str, user_id: str) -> frozenset[str]:
        with self._lock:
            if (workspace_id, user_id) not in self._users:
                raise NotFoundError(f"user {user_id!r} was not found")
            return frozenset(
                group_id
                for (group_workspace, group_id), members in self._members.items()
                if group_workspace == workspace_id and user_id in members
            )

    def context_for(self, workspace_id: str, user_id: str) -> UserContext:
        user = self.get_user(workspace_id, user_id)
        return UserContext(
            user_id=user.user_id,
            workspace_id=user.workspace_id,
            group_ids=self.groups_for(workspace_id, user_id),
        )

    def list_users(self, workspace_id: str) -> tuple[User, ...]:
        with self._lock:
            return tuple(
                sorted(
                    (user for user in self._users.values() if user.workspace_id == workspace_id),
                    key=lambda user: user.user_id,
                )
            )

    def list_groups(self, workspace_id: str) -> tuple[Group, ...]:
        with self._lock:
            return tuple(
                sorted(
                    (group for group in self._groups.values() if group.workspace_id == workspace_id),
                    key=lambda group: group.group_id,
                )
            )

    def members_of(self, workspace_id: str, group_id: str) -> frozenset[str]:
        key = (workspace_id, group_id)
        with self._lock:
            if key not in self._groups:
                raise NotFoundError(f"group {group_id!r} was not found")
            return frozenset(self._members[key])

    @staticmethod
    def validate_context(context: UserContext, directory: GroupDirectory) -> UserContext:
        """Return a directory-backed context, ignoring caller-supplied groups."""
        directory.get_user(context.workspace_id, context.user_id)
        return UserContext(
            context.user_id,
            context.workspace_id,
            directory.groups_for(context.workspace_id, context.user_id),
            context.is_workspace_admin,
        )

    @staticmethod
    def _require_id(value: str, field_name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{field_name} must be a non-empty string")


def user_ids(users: Iterable[User]) -> tuple[str, ...]:
    """Return stable user IDs from a user collection."""
    return tuple(sorted(user.user_id for user in users))
