import streamlit as st
import sqlite3
import hashlib
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import google.generativeai as genai
import os
from dotenv import load_dotenv
from streamlit_option_menu import option_menu
from PyPDF2 import PdfReader


# Load environment variables for API keys
load_dotenv()
genai.configure(api_key = os.getenv('GOOGLE_API_KEY'))

# Initialize the Gemini model 
gemini = genai.GenerativeModel("gemini-2.0-flash")

# Database and upload configurations
DB_NAME = "healthmate.db"
UPLOAD_DIR = "user_uploaded_files"  # same as trainer's setup

# Initialize database function
def init_db():
    with sqlite3.connect(DB_NAME) as conn:
        # users table for authentication
        conn.execute("""
        CREATE TABLE IF NOT EXISTS users(
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            date_of_birth TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        )
        """)

        # files table to track uploaded documents
        conn.execute("""
        CREATE TABLE IF NOT EXISTS files(
            file_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
        """) 

    print("Database and Tables initialized")  


# Simple password hashing function 
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


# User signup function with error handling
def sign_up(first_name, last_name, date_of_birth, email, password):
    with sqlite3.connect(DB_NAME) as conn:
        try:
            conn.execute("""
            INSERT INTO users (first_name, last_name, date_of_birth, email, password)
            VALUES (?, ?, ?, ?, ?)                    
            """, (first_name, last_name, date_of_birth, email, hash_password(password)))
            conn.commit()
            return True, "Account created Successfully, Now you can login"
        
        except sqlite3.IntegrityError:
            return False, "This email is already registered, Try logging in."
        

# User login function
def login(email, password):
    with sqlite3.connect(DB_NAME) as conn:
        user = conn.execute("""
        SELECT user_id, first_name, last_name FROM users WHERE email = ? AND password = ?                            
        """, (email, hash_password(password))).fetchone()
        return user if user else None
    

# Save uploaded file info to database
def save_file(user_id, file_name, file_path):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
        INSERT INTO files (user_id, file_name, file_path)
        VALUES (?, ?, ?)
        """, (user_id, file_name, file_path))
        conn.commit()


# Get all files for a specific user
def get_user_files(user_id):
    with sqlite3.connect(DB_NAME) as conn:
        files = conn.execute("""
        SELECT file_name, file_path FROM files where user_id = ?
        """, (user_id,)).fetchall()
        return files
    

# Delete file from database and filesystem
def delete_file(user_id, file_name):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
        DELETE FROM files WHERE (user_id, file_name) = (?, ?)
        """, (user_id, file_name)).fetchall()
        conn.commit()

# Run database initialization
init_db()

# Set up embeddings for RAG system (learned from training notebooks)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# Text chunking function - splits long text into smaller pieces
def get_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 10000,   # size of each chunk
        chunk_overlap = 200   # overlap between chunks to maintain context
    )
    chunks = text_splitter.split_text(text)  # split the text
    return chunks

# Create vector database from text chunks  
def get_vector_store(text_chunks):
    # Create FAISS vector store with embeddings (from training)
    vector_db = FAISS.from_texts(text_chunks, embeddings)
    return vector_db

# Retrieve relevant text based on user question
def get_rel_text(user_query, vector_db):
    # Search for most similar text chunk
    similar_docs = vector_db.similarity_search(user_query, k=1)
    if similar_docs:
        return similar_docs[0].page_content
    else:
        return "No relevant information found."

# Generate response using retrieved context and chat history
def bot_response(model, query, relevant_texts, history):
    # Combine all relevant texts into one context
    context = " ".join(relevant_texts)
    
    # Create a detailed prompt for the medical bot
    prompt = f"""

    This is the context of the document
    Context : {context}
    And this is the User Query
    User : {query}
    And this is the history of the conversation
    History : {history}

    Please generate a response to the user query based on the context and the history of the conversation.
    The questions might be asked related to the provided context, and may also be in terms of the medical field, diseases, biology, etc.
    Answer the question with respect to the context provided, you can also use your additional knowledge too, but do not ignore the content of the provided medical report.
    Answer the following queries like a professional doctor, having a lot of knowledge on the basis of report context.

    Bot :

    """

    # Generate response with some creativity
    response = model.generate_content(
        prompt,
        generation_config = genai.GenerationConfig(
            temperature = 0.68  # balanced creativity
        )
    )

    return response.text


# Create the CuraBot model with specific instructions
model = genai.GenerativeModel(model_name="gemini-2.0-flash",
    system_instruction = """"

    Your name is "CuraBot" and you are a doctor who gives the medications and let the user know the disease he is suffering from based on the symptoms he provides.

    Your Roles:
    1) you are a healthbot, who is intelligent in finding the particular disease or list of diseases based on the symptoms provided .
    2) you are a doctor, you should let the user know through which he is suffering based on the symptoms provided.
    3) If possible you can also give the medications for that particular symptom which user is encountering
    4) the best and the most important part is that you should tell him what he is suffering from, based on the symptoms provided by him.

    Points to remember:
    1) You should engage with the user like a fellow doctor, and give the user proper reply for his queries
    2) The conentration and the gist of the conversation no need to be completely based on the symptoms or diagnosis, your flow of chat should be more like a human conversation.
    3) If the conversation goes way too out of medicine and healthcare or if the user input is abusive, let the user know that the content is abusive and we cannot tolerate suh inputs.
    4) The important part is that you should not anywhere mention, "You should consult a doctor for furthr diagnosis"

    """)  # kept typos from trainer's original code

# Streamlit page configuration
st.set_page_config(page_title="HealthMate", page_icon="🩺", layout="wide")

# Initialize session state for chat messages (notebook style)
if 'chat_history_gemini' not in st.session_state:
    st.session_state.chat_history_gemini = {}

# Create sidebar menu using option_menu
with st.sidebar:
    selected = option_menu(
        "Menu", ["Landing Page", "Login/Signup", "Consultation Bot", "Medical Record Bot"],
        icons = ["house", "person", "chat-dots", "file-medical"],
        menu_icon = "cast", default_index=0
    )

# LOGIN/SIGNUP PAGE
if selected == "Login/Signup":
    st.header("Login/ Signup")

    # Check if user is already logged in
    if "user_id" in st.session_state:
        st.info(f"You are logged in as {st.session_state['first_name']} {st.session_state['last_name']}")
        if st.button("Logout"):
            st.session_state.clear()
            st.success("Logged Out Successfully!")

    else:
        # Show login/signup options
        action = st.selectbox("Select an action", ['Login', 'Sign Up'])

        if action == "Sign Up":
            st.subheader("Sign Up")
            first_name = st.text_input("First Name")
            last_name = st.text_input("Last Name")
            dob = st.date_input("Date Of Birth")
            email = st.text_input("Email")
            password = st.text_input("Password", type='password')

            if st.button("Sign Up"):
                success, msg = sign_up(first_name, last_name, dob, email, password)
                if success:
                    st.success(msg)
                else:
                    st.error(msg)

        elif action == "Login":
            st.subheader("Login")
            email = st.text_input("Email")
            password = st.text_input("Password", type='password')
            
            if st.button("Login"):
                user = login(email, password)
                if user:
                    # Store user info in session
                    st.session_state['user_id'], st.session_state['first_name'], st.session_state['last_name'] = user
                    st.success(f"Logged in as: {user[1]} {user[2]}!")
                    # Initialize chat history for new user (notebook style)
                    if st.session_state['user_id'] not in st.session_state.chat_history_gemini:
                        st.session_state.chat_history_gemini[st.session_state['user_id']] = []
                else:
                    st.error("Invalid Email or Password")


# CONSULTATION BOT PAGE
if selected == "Consultation Bot":
    st.subheader("Chat with CuraBot")
    
    # Check if user is logged in
    if 'user_id' not in st.session_state:
        st.warning("Please login to access the CuraBot")
    else:
        st.info(f"Welcome {st.session_state['first_name']} !!")
        st.write("Describe your symptoms and get insights on possible conditions and treatments.")
        
        # Get chat history for current user (notebook style like txt_history)
        user_id = st.session_state['user_id']
        if user_id not in st.session_state.chat_history_gemini:
            st.session_state.chat_history_gemini[user_id] = []
        
        txt_history = st.session_state.chat_history_gemini[user_id]

        # Start chat session with history (like notebook)
        chat_bot = model.start_chat(history=txt_history)

        # Display previous chat messages
        for message in txt_history:
            if message['role'] == 'user':
                st.chat_message('user').markdown(message['parts'])
            else:
                st.chat_message('assistant').markdown(message['parts'])

        # Get new user input
        user_question = st.chat_input("Type your message here: ")

        if user_question:
            # Show user message
            st.chat_message("user").markdown(user_question)
            
            # Add user message to history (notebook style)
            user_append = {
                'role' : 'user',
                'parts' : user_question
            }
            txt_history.append(user_append)

            # Generate bot response
            with st.spinner("Thinking..."):
                response = chat_bot.send_message(user_question)

                # Show bot response
                st.chat_message("assistant").markdown(response.text)

                # Add bot response to history (notebook style)
                bot_append = {
                    'role' : 'model',
                    'parts' : response.text
                }
                txt_history.append(bot_append)

            # Save updated chat history
            st.session_state.chat_history_gemini[user_id] = txt_history


# MEDICAL RECORD BOT PAGE  
if selected == "Medical Record Bot":
    st.subheader("Medical Record Reader")

    if 'user_id' not in st.session_state:
        st.warning("Please login to access the Medical Record Bot")
    else:
        # Feature selection
        with st.expander("Select the feature ", expanded = True):
            choice = st.radio(
                label = "Select an option",
                options = ["Upload Medical Report", "Chat with Medical Recport Bot"]
            )

        st.info(f"Welcome {st.session_state['first_name']} !!")

        # FILE UPLOAD SECTION
        if choice == "Upload Medical Report":
            # File uploader widget
            file = st.file_uploader(label = "Upload your medical report", type = 'pdf')

            if file:
                file_name = file.name
                # Create unique file path for each user
                file_path = os.path.join(UPLOAD_DIR, f"{st.session_state['user_id']}_{file_name}")
                
                # Make sure upload directory exists
                os.makedirs(UPLOAD_DIR, exist_ok=True)

                # Save file button
                if st.button("Save file"):
                    # Save the uploaded file content (fixed the bug)
                    with open(file_path, 'wb') as f:
                        f.write(file.getbuffer())
                    
                    # Then save file info to database
                    save_file(st.session_state['user_id'], file_name, file_path)
                    st.success(f"File {file_name} saved successfully!")

            # Show uploaded files
            st.subheader("Your Uploaded Files")
            files = get_user_files(st.session_state['user_id'])
            
            if files:
                # List all files with delete option
                for file_name, file_path in files:
                    st.markdown(f"- {file_name}")
                    if st.button(f"Delete {file_name}"):
                        delete_file(st.session_state['user_id'], file_name)
                        # Also remove physical file
                        if os.path.exists(file_path):
                            os.remove(file_path)
                        st.success(f"File {file_name} deleted successfully!")

                # File content viewer
                st.subheader("File Content Viewer")
                s_file = st.selectbox(
                    label = "Select the file", 
                    options = [filename for filename, filepath in files]
                )

                # Helper function to get file path
                def get_value(filename, file_list):
                    for name, path in file_list:
                        if name == filename:
                            return path
                    return None
                
                if s_file:
                    file_path = get_value(s_file, files)
                    if st.button("View Content"):
                        with st.spinner("Reading file content..."):
                            # Extract text from PDF
                            pdf_reader = PdfReader(file_path)
                            text = ''
                            for page in pdf_reader.pages:
                                text += page.extract_text()

                            st.subheader(f"Content of {s_file}")
                            st.write(text)
            else:
                st.info("No files uploaded yet.")

        # CHAT WITH MEDICAL REPORT BOT SECTION (RAG Implementation)
        elif choice == "Chat with Medical Recport Bot":
            files = get_user_files(st.session_state['user_id'])
            
            if not files:
                st.warning("Please upload medical reports first!")
            else:
                # Step 1: File selection
                st.subheader("📄 Select Medical Report")
                selected_file = st.selectbox(
                    "Choose a medical report:", 
                    options=[filename for filename, _ in files]
                )
                
                if selected_file:
                    # Step 2: Find the file path
                    file_path = None
                    for filename, path in files:
                        if filename == selected_file:
                            file_path = path
                            break
                    
                    # Step 3: Process PDF and create vector database (only once per file)
                    if f"processed_{selected_file}" not in st.session_state:
                        st.info("🔄 Processing your medical report... This may take a moment.")
                        
                        # Read PDF content with error handling
                        with st.spinner("Reading PDF..."):
                            try:
                                # Check if file exists and has content
                                if not os.path.exists(file_path):
                                    st.error(f"File {selected_file} not found. Please upload the file again.")
                                    st.stop()
                                
                                if os.path.getsize(file_path) == 0:
                                    st.error(f"File {selected_file} is empty. Please upload a valid PDF file.")
                                    st.stop()
                                
                                pdf_reader = PdfReader(file_path)
                                full_text = ''
                                for page in pdf_reader.pages:
                                    full_text += page.extract_text()
                                
                                if not full_text.strip():
                                    st.error("No text found in the PDF. Please upload a text-based PDF file.")
                                    st.stop()
                                    
                            except Exception as e:
                                st.error(f"Error reading PDF file: {str(e)}")
                                st.error("Please make sure you uploaded a valid PDF file and clicked 'Save file'.")
                                st.stop()
                        
                        # Create vector database using RAG approach
                        with st.spinner("Creating knowledge base..."):
                            # Split text into chunks
                            text_chunks = get_chunks(full_text)
                            
                            # Create vector store for similarity search
                            vector_db = get_vector_store(text_chunks)
                            
                            # Store processed data in session
                            st.session_state[f"processed_{selected_file}"] = {
                                'text': full_text,
                                'vector_db': vector_db
                            }
                        
                        st.success("✅ Medical report processed successfully!")
                    
                    # Step 4: Chat Interface
                    st.subheader(f"💬 Chat about: {selected_file}")
                    st.write("Ask questions about your medical report!")
                    
                    # Initialize chat history for this specific file
                    chat_key = f"chat_{st.session_state['user_id']}_{selected_file}"
                    if chat_key not in st.session_state:
                        st.session_state[chat_key] = []
                    
                    # Display previous chat messages
                    for message in st.session_state[chat_key]:
                        if message['role'] == 'user':
                            st.chat_message("user").markdown(f"**You:** {message['content']}")
                        else:
                            st.chat_message("assistant").markdown(f"**Medical Bot:** {message['content']}")
                    
                    # Step 5: Handle new user questions
                    user_question = st.chat_input("Ask me anything about your medical report...")
                    
                    if user_question:
                        # Add user question to chat
                        st.session_state[chat_key].append({
                            'role': 'user', 
                            'content': user_question
                        })
                        st.chat_message("user").markdown(f"**You:** {user_question}")
                        
                        # Process question using RAG system
                        with st.spinner("🔍 Analyzing your medical report..."):
                            # Get processed data
                            processed_data = st.session_state[f"processed_{selected_file}"]
                            vector_db = processed_data['vector_db']
                            
                            # Find relevant information using similarity search
                            relevant_info = get_rel_text(user_question, vector_db)
                            
                            # Get recent chat history for context
                            recent_chat = []
                            for msg in st.session_state[chat_key][-4:]:  # Last 4 messages only
                                recent_chat.append(f"{msg['role']}: {msg['content']}")
                            chat_history_text = "\n".join(recent_chat)
                            
                            # Generate response using retrieved information
                            bot_answer = bot_response(
                                gemini,
                                user_question, 
                                [relevant_info],  # relevant text from document
                                chat_history_text
                            )
                            
                            # Add bot response to chat
                            st.session_state[chat_key].append({
                                'role': 'assistant', 
                                'content': bot_answer
                            })
                            st.chat_message("assistant").markdown(f"**Medical Bot:** {bot_answer}")


# LANDING PAGE
if selected == "Landing Page":
    st.title("🩺 HealthMate")
    st.markdown("### Your AI-Powered Health Companion")
    
    # Create two columns for features
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🤖 CuraBot - Health Consultation")
        st.write("Get instant health insights based on your symptoms")
        st.info("Chat with our AI doctor about your health concerns")
        
    with col2:
        st.subheader("📄 Medical Record Bot")
        st.write("Upload and chat with your medical reports using AI")
        st.info("Ask questions about your uploaded medical documents")
    
    # Show login status
    if 'user_id' not in st.session_state:
        st.warning("⚠️ Please login to access all features!")
    else:
        st.success(f"👋 Welcome back, {st.session_state['first_name']}!")