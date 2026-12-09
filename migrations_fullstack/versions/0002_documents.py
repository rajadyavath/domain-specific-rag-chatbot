"""Private document metadata."""
from alembic import op
import sqlalchemy as sa
revision = '0002_documents'
down_revision = '0001_accounts'
branch_labels = None
depends_on = None

def upgrade():
    op.create_table('documents', sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id', ondelete='CASCADE'), nullable=False),
        sa.Column('original_filename', sa.String(255), nullable=False),
        sa.Column('storage_key', sa.String(32), nullable=False, unique=True),
        sa.Column('size_bytes', sa.Integer(), nullable=False),
        sa.Column('sha256', sa.String(64), nullable=False),
        sa.Column('page_count', sa.Integer(), nullable=False),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_index('ix_documents_user_id', 'documents', ['user_id'])

def downgrade():
    op.drop_table('documents')
