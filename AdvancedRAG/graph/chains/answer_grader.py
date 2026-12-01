from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class GradeAnswer(BaseModel):

    # bool: the model must answer True (yes) or False (no)
    # description: tells the model what this field means, so it knows what to fill in
    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
llm = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")
structured_llm_grader = llm.with_structured_output(GradeAnswer)

# Check #3: does the answer really answer the user's question?
system = """You are a grader assessing whether an answer addresses / resolves a question \n
     Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

answer_grader: RunnableSequence = answer_prompt | structured_llm_grader
