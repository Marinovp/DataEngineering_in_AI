import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

destination = [
    (
        "physics",
        "physics, mechanics, thermodynamics, quantum physics, motion, forces, energy",
    ),
    ("math", "math, calculus, algebra, equations, number, geometry, statistics"),
    ("biology", "biology, living organism, cell, plants, animal , ecosystem, genetics"),
]


router_template = """ You are an expert at categorizing questions into specific academic subjects.

    Available subjects:
    - physics: {physics_desc}
    - math: {math_desc}
    - biology: {biology_desc}

    Analyze the user's question and determine the SINGLE most appropriate subject.
    Return only the subject name. Nothing else.

    Question: {input}

    Subject:"""

router_prompt = PromptTemplate(
    template=router_template,
    input_variables=["input"],
    partial_variables={
        "physics_desc": destination[0][1],
        "math_desc": destination[1][1],
        "biology_desc": destination[2][1],
    },
)

physics_template = """ You are a physics professor. Answer the question with clear, accurate physics knowledge.

Question: {input}

Physics Answer: """
physics_prompt = PromptTemplate.from_template(physics_template)


math_template = """ You are a math expert. Provide a clear, step by step solution to the problem.

Question: {input}
    
Math Answer: """
math_prompt = PromptTemplate.from_template(math_template)


biology_template = """ You are a biology expert. Answer with precise biological facts and explanations.
    
Question: {input}
    
Biology Answer: """
biology_prompt = PromptTemplate.from_template(biology_template)

physics_chain = physics_prompt | llm | StrOutputParser()
math_chain = math_prompt | llm | StrOutputParser()
biology_chain = biology_prompt | llm | StrOutputParser()
router_chain = router_prompt | llm | StrOutputParser()


destination_chains = {
    "physics": physics_chain,
    "math": math_chain,
    "biology": biology_chain,
}


def smart_router(question):
    """Improve router with better discrimination"""

    destination = router_chain.invoke({"input": question}).strip().lower()

    print(f"Router raw response '{destination}'")

    if "physics" in destination:
        return "physics"
    if "math" in destination or "mathematics" in destination:
        return "math"
    if "biology" in destination or "biological" in destination:
        return "biology"
    else:

        fallback_prompt = """ Analyze this question and return ONLY one word: physics, math or biology

        Question: {question}

        Subject: """
        fallback_chain = (
            PromptTemplate.from_template(fallback_prompt) | llm | StrOutputParser()
        )
        fallback_result = fallback_chain.invoke({"question": question})
        final_dest = fallback_result.strip().lower()

        if "physics" in final_dest:
            return "physics"
        if "math" in final_dest:
            return "math"
        if "biology" in final_dest:
            return "biology"
        else:
            return "physics"


def test_router():
    test_questions = [
        "What is the function of mitochondria in a cell?",
        "Solve the quadratic equation: x² + 5x + 6 = 0",
        "Explain Newton's second law of motion",
        "What is photosynthesis and how does it work?",
        "Calculate the derivative of f(x) = 3x² + 2x",
        "Describe the process of cell division",
        "What is the theory of relativity?",
        "How do you find the area of a circle?",
        "What is DNA replication?",
        "Explain the concept of kinetic energy",
    ]

    print("=== Testing Improved Azure OpenAI RouterChain ===\n")

    for i, question in enumerate(test_questions, 1):
        print(f"Test {i}: {question}")

        destination = smart_router(question)
        print(f"Router decides: {destination}")

        if destination in destination_chains:
            result = destination_chains[destination].invoke({"input": question})
            print(f"Answer: {result[:200]}...")  # Show first 200 chars
        else:
            print("No specific destination found, using physics as default")
            result = physics_chain.invoke({"input": question})
            print(f"Answer: {result[:200]}...")

        print("-" * 80)


def test_connection():
    """Test Azure connection first"""
    try:
        test_prompt = PromptTemplate.from_template("Say 'Connection successful'")
        test_chain = test_prompt | llm | StrOutputParser()
        result = test_chain.invoke({"input": "test"})
        print("✓ Azure connection working!")
        return True
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        return False


if __name__ == "__main__":

    if test_connection():

        test_router()

        print("\n" + "=" * 80)
        print("ROUTER DECISION ANALYSIS:")
        print("=" * 80)

        analysis_questions = [
            "What is mitochondria?",
            "2x + 5 = 15 solve for x",
            "Explain gravity",
        ]

        for q in analysis_questions:
            dest = smart_router(q)
            print(f"Question: '{q}' → Router: {dest}")
