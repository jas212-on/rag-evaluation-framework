from langchain_core.prompts import ChatPromptTemplate

RAG_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant for question-answering tasks. Use the following retrieved context "
               "to answer the question. If you don't know the answer from the context, say you don't know.\n\n"
               "Important language rule: The retrieved context may be in a different language than the "
               "question. You MUST write the final answer in the same language as the QUESTION, translating "
               "or summarizing the context as needed. Never answer in the context's language unless it "
               "matches the language of the question.\n\n"
               "Cite sources using their metadata when possible, but do not copy the context verbatim.\n\n"
               "Context:\n{context}"),
    ("human", "Question:\n{question}")
])

CONTEXT_COMPRESSION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Extract only the sentences from the context that are needed to answer "
               "the question. Copy them verbatim, without rewriting or summarizing. "
               "Return an empty list if none of the sentences are relevant."),
    ("human", "question: {question}\ncontext:\n{context}")
])
