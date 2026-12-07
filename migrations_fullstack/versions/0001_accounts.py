"""Initial account and conversation tables."""
from alembic import op
import sqlalchemy as sa
revision = '0001_accounts'
down_revision = None
branch_labels = None
depends_on = None

def created():
    return sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)

def upgrade():
    op.create_table('users', sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('email', sa.String(254), nullable=False, unique=True),
        sa.Column('password_hash', sa.String(512), nullable=False), created())
    op.create_table('conversations', sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id', ondelete='CASCADE'), nullable=False),
        sa.Column('title', sa.String(200), nullable=False), created())
    op.create_index('ix_conversations_user_id','conversations',['user_id'])
    op.create_table('messages', sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('conversation_id', sa.Integer(), sa.ForeignKey('conversations.id', ondelete='CASCADE'), nullable=False),
        sa.Column('role', sa.String(16), nullable=False), sa.Column('content', sa.Text(), nullable=False),
        sa.Column('model_mode', sa.String(16)), sa.Column('sources', sa.JSON()), sa.Column('latency_ms', sa.Float()),
        created(), sa.CheckConstraint("role IN ('user','assistant')", name='ck_message_role'))
    op.create_index('ix_messages_conversation_id','messages',['conversation_id'])

def downgrade():
    op.drop_table('messages')
    op.drop_table('conversations')
    op.drop_table('users')
