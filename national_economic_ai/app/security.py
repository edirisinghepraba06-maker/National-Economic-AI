"""
security.py - "authentication and permissions" (demo level).

The caller sends a header:  X-Token: <token>
We look up the role for that token. Replace with real login (OAuth/JWT) for production.
"""
from fastapi import Header, HTTPException

from app.config import TOKENS


def current_role(x_token: str = Header(default="")) -> str:
    role = TOKENS.get(x_token)
    if role is None:
        raise HTTPException(status_code=401, detail="Missing or invalid X-Token header.")
    return role
