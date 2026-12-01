from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
llm = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")


class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""

    # bool: the model must answer True (yes) or False (no)
    # description: tells the model what this field means, so it knows what to fill in
    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeHallucinations)

# Check #2: is the answer based on the texts, or did the model make it up (hallucination)?
system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n
     Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""
hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ]
)

hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader
