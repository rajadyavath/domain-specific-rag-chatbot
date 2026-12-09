"""Authenticated single-turn document QA with atomic message persistence."""
import time
from copy import deepcopy
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from .models import Conversation, Message
from .conversations import MessageResponse
from .retrieval import SearchInput, retrieve_private
from .inference import InferenceUnavailable, InferenceTimeout


class ChatInput(SearchInput):
    mode: Literal['base', 'finetuned'] = 'base'

    @field_validator('question', mode='before')
    @classmethod
    def trim_question(cls, value):
        return value.strip() if isinstance(value, str) else value


class ChatResponse(BaseModel):
    user_message: MessageResponse
    assistant_message: MessageResponse
    verification_status: str


def chat_router(session, current_user, inference):
    router = APIRouter(tags=['Chat'])

    @router.get('/inference/health')
    def health(user=Depends(current_user)):
        return inference.health()

    @router.get('/inference/models')
    def models(user=Depends(current_user)):
        return {'modes': inference.modes()}

    @router.post('/conversations/{conversation_id}/messages', response_model=ChatResponse, status_code=201)
    def send(conversation_id: int, body: ChatInput, user=Depends(current_user), db=Depends(session)):
        owner_id = user.id
        owned = select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == owner_id)
        if db.scalar(owned) is None:
            raise HTTPException(404, 'Conversation not found')
        if body.mode not in inference.modes():
            raise HTTPException(503, 'Inference mode unavailable')
        start = time.perf_counter()
        evidence = retrieve_private(db, user, body)
        db.rollback()  # release read transaction before generation
        if not evidence:
            raise HTTPException(409, 'No indexed document evidence available')
        try:
            result = inference.generate(body.question, deepcopy(evidence), body.mode)
        except InferenceTimeout:
            raise HTTPException(504, 'Inference timed out') from None
        except InferenceUnavailable:
            raise HTTPException(503, 'Inference unavailable') from None
        sources = [evidence[i] for i in dict.fromkeys(result.used_indices)]
        try:
            if db.scalar(owned.with_for_update()) is None:
                raise HTTPException(404, 'Conversation not found')
            question = Message(conversation_id=conversation_id, role='user', content=body.question)
            answer = Message(conversation_id=conversation_id, role='assistant', content=result.answer,
                             model_mode=body.mode, sources=sources, latency_ms=(time.perf_counter()-start)*1000)
            db.add(question)
            db.flush()
            db.add(answer)
            db.flush()
            response = ChatResponse(user_message=MessageResponse.model_validate(question),
                                    assistant_message=MessageResponse.model_validate(answer),
                                    verification_status=result.verification_status)
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            raise HTTPException(503, 'Message persistence failed') from None
        return response

    return router
