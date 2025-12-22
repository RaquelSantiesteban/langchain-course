import os

from dotenv import load_dotenv
from operator import itemgetter #fetches items
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough #deja pasar el input sin ningun cambio
#da la opcion de añadir keys adicionales si el input es un dict
from langchain_core.messages import HumanMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("Initializing components...")

embeddings = GoogleGenerativeAIEmbeddings(api_key=os.environ["GOOGLE_API_KEY"], model="gemini-embedding-001")
llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash")

vectorstore = PineconeVectorStore( #usaremos sus searching capabilities
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)


retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # solo cogemos el top 3 chunks
# nos devuelve un VectorStoreRetriever object, un runnable
# runnea _get_relevant_documents

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)



# ============================================================================
# Option 1: Use implementation WITHOUT LCEL
# ============================================================================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)

    # Step 2: Format documents into context string
    context = format_docs(docs)

    # Step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke LLM with the formatted messages
    response = llm.invoke(messages)

    # Step 5: Return the content
    return response.content
#en langsmith, cada llamada a llm sale por separado (difficult to trace)




# ============================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH
# ============================================================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    retrieval_chain = (
        #format_docs es una funcion, no un langchain runnable (no tiene invoke method)
        #pero langchain lo convierte en runnables al usar LCEL: RunnableLambda(format_docs)
        
        #prompt_template tiene que recibir dos inputs (context, question)
        #context va a ser la salida de retriever | format_docs
        
        # RunnablePassthrough.assign crea un neuvo diccionario que combina el input 
        # field (question) con el computed field (itemgetter("question") | retriever | format_docs)
        # es decir, añadimos al diccionario una nueva key, "context", con el valor:
        # itemgetter("question") | retriever | format_docs
        
        # input de la chain es un diccionario con la key "question"
        
        # al final tenemos un dict:
        #{"question": "what is Pinecone in machine learning?",
        # "context": "doc1\n\ndoc2\n\ndoc3"}
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser() #acces the response.content key
    )
    return retrieval_chain



if __name__ == "__main__":
    print("Retrieving...")

    # Query
    query = "what is Pinecone in machine learning?"
    
    
    # ========================================================================
    # Option 0: Raw invocation without RAG
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)
    
    
    # ========================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)
    
    

    # ========================================================================
    # Option 2: Use implementation WITH LCEL (Better Approach)
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCEL - Better Approach")
    print("=" * 70)
    print("Why LCEL is better:")
    print("- More concise and declarative")
    print("- Built-in streaming: chain.stream()")
    print("- Built-in async: chain.ainvoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    print("=" * 70)

    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)