"""Replay a bounded conversation from this tab. Vercel workers share no SQLite disk."""
from typing import Annotated
from fastapi import FastAPI
from pydantic import BaseModel, Field
from dialogue import new_state, respond

app = FastAPI()


class Turn(BaseModel):
    message: str = Field(min_length=1, max_length=600)
    history: list[Annotated[str, Field(max_length=600)]] = Field(default_factory=list, max_length=100)


@app.post("/{path:path}")
def chat(turn: Turn):
    state = new_state()
    for message in turn.history:
        respond(state, message)
    return respond(state, turn.message)
