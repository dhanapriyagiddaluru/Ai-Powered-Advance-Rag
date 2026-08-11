from langchain_community.chat_message_histories import SQLChatMessageHistory
from core.config import settings
from core.logger import get_logger
import sqlalchemy

logger = get_logger(__name__)

# Ensure the database exists by creating it if it doesn't
try:
    if not settings.MYSQL_URL.startswith("sqlite"):
        base_url = settings.MYSQL_URL.rsplit('/', 1)[0]
        db_name = settings.MYSQL_URL.rsplit('/', 1)[1]
        
        engine = sqlalchemy.create_engine(base_url)
        with engine.connect() as conn:
            conn.execute(sqlalchemy.text(f"CREATE DATABASE IF NOT EXISTS {db_name}"))
            conn.commit()
except Exception as e:
    logger.warning(f"Could not auto-create MySQL database (it may already exist or MySQL is unreachable): {e}")

def get_chat_history(session_id: str) -> SQLChatMessageHistory:
    """
    Returns a SQLChatMessageHistory object for the given session ID,
    persisted in MySQL.
    """
    return SQLChatMessageHistory(
        session_id=session_id,
        connection_string=settings.MYSQL_URL,
        table_name="chat_history"
    )
