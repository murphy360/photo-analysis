import hmac

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    # compare_digest takes the same time whatever the key, so a caller cannot learn it a
    # character at a time.
    if x_api_key is None or not hmac.compare_digest(
        x_api_key.encode(), settings.photo_service_api_key.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header",
        )
