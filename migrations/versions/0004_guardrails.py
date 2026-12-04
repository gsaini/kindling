"""Guardrail policies on API keys, and the rule that blocked a reply on usage events.

Every new column is nullable: existing keys get NULL, which means no policy, so nothing changes
until an admin sets one. No reply or patient text is stored.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-02
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("api_keys", sa.Column("guard_rule_name", sa.String(100), nullable=True))
    op.add_column("api_keys", sa.Column("guard_rule_text", sa.Text(), nullable=True))
    op.add_column("api_keys", sa.Column("guard_filter", sa.String(100), nullable=True))
    op.add_column("api_keys", sa.Column("max_reply_tokens", sa.Integer(), nullable=True))
    op.create_check_constraint(
        "ck_api_keys_one_guard_rule", "api_keys", "guard_rule_name IS NULL OR guard_rule_text IS NULL"
    )
    op.add_column("usage_events", sa.Column("blocked_rule", sa.String(100), nullable=True))


def downgrade() -> None:
    op.drop_column("usage_events", "blocked_rule")
    op.drop_constraint("ck_api_keys_one_guard_rule", "api_keys", type_="check")
    op.drop_column("api_keys", "max_reply_tokens")
    op.drop_column("api_keys", "guard_filter")
    op.drop_column("api_keys", "guard_rule_text")
    op.drop_column("api_keys", "guard_rule_name")
