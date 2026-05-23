import os
import redis
import hashlib

from dotenv import load_dotenv

load_dotenv()

REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
REDIS_TTL = int(os.getenv('REDIS_TTL', 300))  # 5 minutes


# Create Redis client
redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    db=0,
    decode_responses=True
)


def make_cache_key(question: str) -> str:
    """
    Create a consistent cache key from a question.
    Normalize: lowercase, strip whitespace, then MD5 hash.
    """

    normalized = question.lower().strip()

    return 'rag:' + hashlib.md5(normalized.encode()).hexdigest()


def get_cached_answer(question: str) -> str | None:
    """Return cached answer or None if not found."""

    key = make_cache_key(question)

    return redis_client.get(key)


def set_cached_answer(question: str, answer: str) -> None:
    """Store answer in Redis with TTL."""

    key = make_cache_key(question)

    redis_client.setex(key, REDIS_TTL, answer)


def delete_cached_answer(question: str) -> bool:
    """Manually invalidate a cached answer."""

    key = make_cache_key(question)

    return bool(redis_client.delete(key))


def get_cache_stats() -> dict:
    """Return Redis server statistics."""

    info = redis_client.info()

    return {
        'connected_clients': info['connected_clients'],
        'used_memory_human': info['used_memory_human'],
        'keyspace_hits': info['keyspace_hits'],
        'keyspace_misses': info['keyspace_misses'],
    }


# --- Test ---
if __name__ == '__main__':
    set_cached_answer('test question', 'test answer')

    print(get_cached_answer('test question'))

    print(get_cache_stats())