from flask_sqlalchemy import SQLAlchemy
import csv
from io import StringIO
from sqlalchemy import inspect, or_, MetaData
from sqlalchemy.types import DateTime
from datetime import datetime

# Naming convention so Alembic batch migrations on SQLite can handle
# constraints properly (all constraints get deterministic names).
naming_convention = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# Initialize SQLAlchemy to make a reference object for main application and extensions to use
db = SQLAlchemy(metadata=MetaData(naming_convention=naming_convention))


# ---------------------------------------------------------------------------
# Multi-user authentication, server-side sessions, and permissions
# ---------------------------------------------------------------------------

class User(db.Model):
    """Application user account (compatible with Flask-Login's UserMixin contract).

    Usernames are unique, lowercase, filesystem-safe identifiers that also name
    the user's portable data directory: ``project_config/users/<username>/``.
    """
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    display_name = db.Column(db.String(128), nullable=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(16), nullable=False, default='user')  # 'admin' | 'user'
    is_active_flag = db.Column('is_active', db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    last_login_at = db.Column(db.DateTime, nullable=True)

    # -- Flask-Login interface ------------------------------------------------
    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def is_anonymous(self) -> bool:
        return False

    @property
    def is_active(self) -> bool:
        return bool(self.is_active_flag)

    def get_id(self) -> str:
        return str(self.id)

    # -- Role & capability interface (shared with future GuestPrincipal) ------
    @property
    def is_admin(self) -> bool:
        return self.role == 'admin'

    @property
    def is_guest(self) -> bool:
        return False

    @property
    def is_ephemeral(self) -> bool:
        return False

    @property
    def can_manage_users(self) -> bool:
        return self.is_admin

    @property
    def can_write_files(self) -> bool:
        # Non-admin users are strictly read-only on disk.
        return self.is_admin

    @property
    def can_edit_meta(self) -> bool:
        # .meta files hold objective shared metadata editable only by Admin.
        return self.is_admin

    @property
    def can_view_task_manager(self) -> bool:
        return self.is_admin

    @property
    def can_view_logs(self) -> bool:
        return self.is_admin

    @property
    def can_manage_db(self) -> bool:
        return self.is_admin

    @property
    def can_train_model(self) -> bool:
        return self.role in ('admin', 'user')

    @property
    def can_rate_files(self) -> bool:
        return True

    def as_public_dict(self) -> dict:
        return {
            'id': self.id,
            'username': self.username,
            'display_name': self.display_name or self.username,
            'role': self.role,
            'is_admin': self.is_admin,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_login_at': self.last_login_at.isoformat() if self.last_login_at else None,
        }


class UserSession(db.Model):
    """Server-side session record so logout, password resets, and user disables
    revoke access immediately across both HTTP and Socket.IO.
    """
    __tablename__ = 'user_sessions'

    id = db.Column(db.Integer, primary_key=True)
    token_hash = db.Column(db.String(64), unique=True, nullable=False, index=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey('users.id', ondelete='CASCADE'),
        nullable=False,
        index=True,
    )
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime, nullable=False)
    last_seen_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    user_agent = db.Column(db.String(256), nullable=True)


class UserFolderPermission(db.Model):
    """Per-user granted VFS folder root (Admin grants explicitly; new users start with none)."""
    __tablename__ = 'user_folder_permissions'
    __table_args__ = (
        db.UniqueConstraint('user_id', 'root_url', 'module_scope'),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey('users.id', ondelete='CASCADE'),
        nullable=False,
        index=True,
    )
    root_url = db.Column(db.String(1024), nullable=False)
    module_scope = db.Column(db.String(64), nullable=False, default='all')
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)


class UserModulePermission(db.Model):
    """Per-user module access override (used to enable extra/external extensions per user)."""
    __tablename__ = 'user_module_permissions'
    __table_args__ = (
        db.UniqueConstraint('user_id', 'module_name'),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey('users.id', ondelete='CASCADE'),
        nullable=False,
        index=True,
    )
    module_name = db.Column(db.String(64), nullable=False)
    enabled = db.Column(db.Boolean, nullable=False, default=True)


class UserInvite(db.Model):
    """Single-use, time-limited (default 24h) registration invite created by an Admin.

    Only the SHA-256 digest of the 256-bit random invite key is persisted so a
    database copy cannot be used to redeem unused invite links.
    """
    __tablename__ = 'user_invites'

    id = db.Column(db.Integer, primary_key=True)
    token_hash = db.Column(db.String(64), unique=True, nullable=False, index=True)
    role = db.Column(db.String(16), nullable=False, default='user')  # 'user' | 'admin'
    note = db.Column(db.String(128), nullable=True)  # Optional admin label (e.g. "For Mom")
    created_by_user_id = db.Column(
        db.Integer,
        db.ForeignKey('users.id', ondelete='SET NULL'),
        nullable=True,
    )
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime, nullable=False)
    used_at = db.Column(db.DateTime, nullable=True)
    used_by_user_id = db.Column(
        db.Integer,
        db.ForeignKey('users.id', ondelete='SET NULL'),
        nullable=True,
    )
    revoked = db.Column(db.Boolean, nullable=False, default=False)


class DevicePairingCode(db.Model):
    """Short-lived (10 min) pairing code for TV / mobile clients (like YouTube TV).

    The TV holds the high-entropy ``device_code`` (only its SHA-256 digest is
    stored here) and displays the short ``user_code`` (e.g. ``K4M-9XP``).
    Once a signed-in user approves the code on ``/account``, a revocable
    ``UserSession`` bearer token is minted and delivered once to the polling TV.
    """
    __tablename__ = 'device_pairing_codes'

    id = db.Column(db.Integer, primary_key=True)
    device_code_hash = db.Column(db.String(64), unique=True, nullable=False, index=True)
    user_code = db.Column(db.String(16), unique=True, nullable=False, index=True)
    device_name = db.Column(db.String(128), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime, nullable=False)
    approved_by_user_id = db.Column(
        db.Integer,
        db.ForeignKey('users.id', ondelete='CASCADE'),
        nullable=True,
    )
    approved_at = db.Column(db.DateTime, nullable=True)
    # Held briefly between user approval and the device's next poll, then cleared.
    issued_token = db.Column(db.String(128), nullable=True)
    consumed_at = db.Column(db.DateTime, nullable=True)


# General purpose table for storing information about files and their respective ratings.
class FilesLibrary(db.Model):
  __table_args__ = (
      db.UniqueConstraint('user_id', 'file_path'),
  )
  id = db.Column(db.Integer, unique=True, primary_key=True)
  user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True, server_default='1', default=1)
  hash = db.Column(db.String, nullable=True, default=None) # place for soft hash derived with blake2 from parts of the file. Could be None if we don't need it.
  hash_algorithm = db.Column(db.String, nullable=True, default=None) # blake2 most of the time or None
  file_path = db.Column(db.String, nullable=True, index=True) # Full url path like this: osfs:///mnt/media/Movies/SomeMovie.mp4
  user_rating = db.Column(db.Float, nullable=True, index=True) # Place for fast lookup that would be synchronized with project_config/users/<username>/memory/ folder
  user_rating_date = db.Column(db.DateTime, nullable=True) # Necessary for training in the future, to know when the user rated the file
  model_rating = db.Column(db.Float, nullable=True, index=True) # Current prediction of the model for this file, based on the all data available to gather (path, metadata, .meta files, etc.)
  model_hash = db.Column(db.String, nullable=True) # Current prediction model hash to know when to update the score

  def as_dict(self):
    return {column.name: getattr(self, column.name) for column in self.__table__.columns}


# Sensitive auth tables/columns excluded from CSV export so credentials,
# live session tokens, invite keys, and device pairing codes are never leaked.
_CSV_EXCLUDED_TABLES = frozenset({'user_sessions', 'user_invites', 'device_pairing_codes'})
_CSV_ALWAYS_EXCLUDED_COLUMNS = frozenset({'password_hash', 'token_hash', 'device_code_hash', 'issued_token'})

def export_db_to_csv(db_session, excluded_columns=None):
    """
    Exports all data from all tables in the database to a CSV string,
    excluding specified BLOB columns.
    """
    if excluded_columns is None:
      excluded_columns = []

    csv_output = StringIO()
    csv_writer = csv.writer(
        csv_output,
        quoting=csv.QUOTE_MINIMAL, 
        escapechar='\\'  
    )

    excluded_set = set(excluded_columns) | _CSV_ALWAYS_EXCLUDED_COLUMNS
    for table_name, table in db.Model.metadata.tables.items():
        if table_name in _CSV_EXCLUDED_TABLES:
            continue
        # Get column names from the table
        inspector = inspect(db.engine)
        column_names = [col.name for col in table.columns if col.name not in excluded_set]

        # Write header
        csv_writer.writerow([f'{table_name}.{col}' for col in column_names])

        # Fetch data for the current table
        query = db_session.query(table)
        for row in query.all():
                row_data = []
                for col in column_names:
                    row_data.append(getattr(row, col))
                csv_writer.writerow(row_data)
    return csv_output.getvalue()

def import_db_from_csv(db_session, csv_data):
    """
    Imports data from csv_data (string) into the database, matching by 'hash' or 'file_path'
    where present.
    Only updates columns that appear in CSV and exist in the DB. 
    Skips columns not in the DB, and adds new rows if no match is found.
    """

    # Convert the incoming string to a CSV reader
    reader = csv.reader(StringIO(csv_data), quoting=csv.QUOTE_MINIMAL, escapechar='\\')

    current_table_name = None
    table_columns = []  # Will hold the list of (col_name_in_db, csv_index)
    for row in reader:
        # Detect if this is a header row: all cells should contain "table_name.column"
        # Example: ["music_library.hash", "music_library.file_path", ...]
        if all("." in cell for cell in row) and len(row) > 0:
            # Parse the table name from the first cell
            first_cell = row[0]
            current_table_name = first_cell.split(".", 1)[0]  # e.g. "music_library"
            
            # Collect columns that appear both in DB and CSV
            # Table object from SQLAlchemy metadata.
            # Never allow CSV import to overwrite auth/session/invite/pairing tables.
            if current_table_name in ('users', 'user_sessions', 'user_invites', 'device_pairing_codes'):
                table_columns = []
                continue
            db_table = db.Model.metadata.tables.get(current_table_name)
            if db_table is None:
                # If table is unknown, skip until next header row
                table_columns = []
                continue
            
            # Build a list of (db_column_name, csv_index)
            # e.g. row = ["music_library.hash", "music_library.file_path", ...]

            # For each CSV column like "music_library.hash", split off after "."
            column_names_from_csv = [col.split(".", 1)[1] for col in row]

            # Filter only existing columns in DB table
            valid_db_cols = set([c.name for c in db_table.columns])
            table_columns = []
            for idx, col_name in enumerate(column_names_from_csv):
                if col_name in valid_db_cols:
                    table_columns.append((col_name, idx))

        else:
            # A data row for the current table
            if not current_table_name or not table_columns:
                # We have data, but no valid table header read yet
                # or table is unknown
                continue

            # Get the correct table from metadata
            db_table = db.Model.metadata.tables[current_table_name]
            # Build a dict of {db_column_name: cell_value} 
            row_data = {}
            for (db_col_name, csv_index) in table_columns:
                if csv_index < len(row):
                    value = row[csv_index]
                    # Convert to datetime if the column is of DateTime type
                    if isinstance(db_table.c[db_col_name].type, DateTime):
                        # Example of the format used in export: 2024-06-29 23:43:21.599813
                        if value:
                            value = datetime.strptime(value, '%Y-%m-%d %H:%M:%S.%f')
                        else:
                            value = None
                    # Convert empty strings to None for non-string fields
                    elif value == "" and not isinstance(db_table.c[db_col_name].type, db.String):
                        value = None
                    row_data[db_col_name] = value

            # Attempt to match an existing record by "hash" or "file_path" if present
            # (scoped to user_id when the table carries per-user rows).
            query_filters = []
            if "hash" in row_data and row_data["hash"]:
                query_filters.append(db_table.c.hash == row_data["hash"])
            if "file_path" in row_data and row_data["file_path"]:
                query_filters.append(db_table.c.file_path == row_data["file_path"])

            has_user_id_col = "user_id" in db_table.c
            user_filter = None
            if has_user_id_col:
                row_user_id = row_data.get("user_id")
                if row_user_id is None:
                    row_user_id = 1
                    row_data["user_id"] = 1
                else:
                    row_user_id = int(row_user_id)
                    row_data["user_id"] = row_user_id
                user_filter = (db_table.c.user_id == row_user_id)

            existing_row = None
            where_clause = None
            if query_filters:
                where_clause = or_(*query_filters)
                if user_filter is not None:
                    where_clause = where_clause & user_filter
                existing_row = db_session.query(db_table).filter(where_clause).first()

            if existing_row:
                # Update existing row via a proper UPDATE statement.
                # (Querying a Table object directly returns immutable Row objects,
                # so setattr cannot be used here.)
                db_session.execute(
                    db_table.update()
                    .where(where_clause)
                    .values(**row_data)
                )
            else:
                # Create new row
                insert_dict = {}
                for col, val in row_data.items():
                    insert_dict[col] = val

                # Insert via the ORM
                db_session.execute(db_table.insert().values(**insert_dict))

    # Commit after all rows are processed
    db_session.commit()