
import os
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain_openrouter import ChatOpenRouter
from langgraph.prebuilt import create_react_agent

from flight_tool import search_flight
from tavily_tool import search_hotel


# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI(
    title="Travel AI Agent API",
    description="AI-powered flight and hotel search API",
    version="1.0.0"
)


# Initialize LLM
llm = ChatOpenRouter(
    model="qwen/qwen4-35b-a3b",
    temperature=0,
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# Initialize tools
tools = [
    search_flight,
    search_hotel
]

# Initialize LangGraph agent
agent = create_react_agent(
    model=llm,
    tools=tools
)


# Request schema
class QueryRequest(BaseModel):
    query: str


# Response schema
class QueryResponse(BaseModel):
    response: str


# Health check endpoint
@app.get("/")
async def root():
    return {
        "status": "success",
        "message": "Travel AI Agent API is running"
    }


# Agent endpoint
@app.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):

    try:
        response = agent.invoke(
            {
                "messages": [
                    ("user", request.query)
                ]
            }
        )

        final_response = response["messages"][-1].content

        return QueryResponse(
            response=final_response
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
