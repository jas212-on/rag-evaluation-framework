from langchain_core.prompts import ChatPromptTemplate

# Faithfulness step 1 (paper Section 3): decompose the answer into statements.
STATEMENT_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Given a question and an answer, create one or more statements from each "
               "sentence in the given answer. Each statement should be a short, focused, "
               "self-contained assertion. Preserve the original meaning; do not add facts."),
    ("human", "question: {question}\nanswer: {answer}"),
])

# Faithfulness step 2 (paper Section 3): verify each statement against the context.
STATEMENT_VERIFICATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Consider the given context and the following statements, then determine "
               "whether each statement is supported by the information present in the "
               "context. Provide a brief explanation for each statement before arriving at "
               "the verdict (Yes/No). Return a verdict for every statement."),
    ("human", "context:\n{context}\n\nstatements:\n{statements}"),
])

# Answer relevance (paper Section 3): generate questions from the answer.
QUESTION_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Generate {n} diverse questions that the given answer could be responding "
               "to. Base each question only on the content of the answer. Return exactly "
               "{n} questions."),
    ("human", "answer: {answer}"),
])

# Context relevance (paper Section 3): extract sentences needed to answer the question.
CONTEXT_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Please extract relevant sentences from the provided context that can "
               "potentially help answer the following question. If no relevant sentences "
               "are found, or if you believe the question cannot be answered from the "
               "given context, return the phrase \"Insufficient Information\". While "
               "extracting candidate sentences you are not allowed to make any changes "
               "to sentences from the given context. Copy the sentences verbatim."),
    ("human", "question: {question}\ncontext:\n{context}"),
])

# Used only when auto-generating an evaluation set from documents.
DATASET_QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Your task is to formulate questions from the given context satisfying the "
               "rules below:\n"
               "1. The question should be fully answered from the given context.\n"
               "2. The question should be framed from a part that contains non-trivial "
               "information.\n"
               "3. The answer should not contain any links.\n"
               "4. The question should be of moderate difficulty.\n"
               "5. The question must be reasonable and must be understood and responded "
               "to by humans.\n"
               "6. Do not use phrases like 'provided context' in the question.\n"
               "Generate {n} distinct questions."),
    ("human", "context:\n{context}"),
])
