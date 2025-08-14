import streamlit as st
from data_processing import preprocess_data
from embedding import retrieve_similar_documents

st.title("Financial Analysis RAG System")

user_query = st.text_input("Enter your query:")
if st.button("Get Insights"):
    results = retrieve_similar_documents(user_query)
    st.write("Similar Documents:")
    for result in results['matches']:
        st.write(result['id'], result['score'])
