from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from .models import Conversation, Message


class TitleInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)

    @field_validator('title', mode='before')
    @classmethod
    def trim_title(cls, value):
        return value.strip() if isinstance(value, str) else value


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    created_at: datetime


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    role: str
    content: str
    model_mode: str | None
    sources: list | None
    latency_ms: float | None
    created_at: datetime


class ConversationDetail(ConversationResponse):
    messages: list[MessageResponse]


def conversation_router(session, current_user):
    router = APIRouter(prefix='/conversations', tags=['Conversations'])

    def owned(db, user, conversation_id):
        chat = db.scalar(select(Conversation).where(
            Conversation.id == conversation_id, Conversation.user_id == user.id))
        if chat is None:
            raise HTTPException(404, 'Conversation not found')
        return chat

    @router.post('', response_model=ConversationResponse, status_code=201)
    def create(body: TitleInput, user=Depends(current_user), db=Depends(session)):
        chat = Conversation(user_id=user.id, title=body.title)
        db.add(chat)
        db.commit()
        db.refresh(chat)
        return chat

    @router.get('', response_model=list[ConversationResponse])
    def list_chats(user=Depends(current_user), db=Depends(session)):
        return db.scalars(select(Conversation).where(Conversation.user_id == user.id)
                          .order_by(Conversation.created_at.desc(), Conversation.id.desc())).all()

    @router.get('/{conversation_id}', response_model=ConversationDetail)
    def detail(conversation_id: int, user=Depends(current_user), db=Depends(session)):
        chat = owned(db, user, conversation_id)
        messages = db.scalars(select(Message).where(Message.conversation_id == chat.id)
                              .order_by(Message.created_at, Message.id)).all()
        return ConversationDetail(**ConversationResponse.model_validate(chat).model_dump(),
                                  messages=[MessageResponse.model_validate(m) for m in messages])

    @router.patch('/{conversation_id}', response_model=ConversationResponse)
    def rename(conversation_id: int, body: TitleInput, user=Depends(current_user), db=Depends(session)):
        chat = owned(db, user, conversation_id)
        chat.title = body.title
        db.commit()
        db.refresh(chat)
        return chat

    @router.delete('/{conversation_id}', status_code=204, response_class=Response)
    def delete(conversation_id: int, user=Depends(current_user), db=Depends(session)):
        chat = owned(db, user, conversation_id)
        db.delete(chat)
        db.commit()
        return Response(status_code=204)

    return router
