from datetime import datetime, timedelta, timezone
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

hasher = PasswordHasher()

def hash_password(password):
    return hasher.hash(password)

def verify_password(encoded, password):
    try:
        return hasher.verify(encoded, password)
    except (InvalidHashError, VerificationError):
        return False

def issue_token(user_id, secret):
    now = datetime.now(timezone.utc)
    return jwt.encode({'sub': str(user_id), 'iat': now, 'exp': now + timedelta(minutes=30),
                       'iss': 'scientific-rag', 'aud': 'scientific-rag-web'}, secret, algorithm='HS256')

def read_token(token, secret):
    payload = jwt.decode(token, secret, algorithms=['HS256'], issuer='scientific-rag',
                         audience='scientific-rag-web', options={'require': ['sub','exp','iat','iss','aud']})
    return int(payload['sub'])
