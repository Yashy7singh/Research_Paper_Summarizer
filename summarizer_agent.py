from typing import TypedDict, Optional, Any 
from langgraph.graph import StateGraph, END, START
from parser import extract_text_from_pdf 
from embedder import chunk_text 
from vectorstore import create_vectorstore
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os 

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") 

class AgentState(TypedDict, total=False):
     pdf_path: Optional[str] 
     query: Optional[str]
     context: str
     vectorstore: Any
     summary: str 
     
     def create_agent(): 
        graph = StateGraph(AgentState)
     
        def process_pdf(state: AgentState):
            pdf_path = state.get("pdf_path")
            query = state.get("query")
            text = extract_text_from_pdf(pdf_path) if pdf_path else query
            chunks = chunk_text(text)
            vectorstore = create_vectorstore(chunks)
            return {"vectorstore": vectorstore, "context": text}

        graph.add_node("process", process_pdf)

        summarizer = LLMChain(
            llm=ChatGoogleGenerativeAI(
             model="gemini-2.5-pro",
             temperature=0.7,
             google_api_key=GOOGLE_API_KEY
         ),
         prompt=PromptTemplate.from_template(
             open("prompts/summarization.txt").read()
         )
     )

        def run_summary(state: AgentState):
            result = summarizer.run(state["context"])
            return {"summary": result}

        graph.add_node("summarize", run_summary)

     # Flow
        graph.add_edge(START, "process")
        graph.add_edge("process", "summarize")
        graph.add_edge("summarize", END)

        return graph.compile()