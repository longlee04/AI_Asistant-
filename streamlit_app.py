import streamlit as st
import requests
import json
import websocket
import os
# import threading
from queue import Queue

# Configuration - Use environment variables for Docker, fallback to localhost
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
WS_BASE_URL = os.getenv("WS_BASE_URL", "ws://localhost:8000")

# Page config
st.set_page_config(
    page_title="An Khang Laptop Assistant",
    page_icon="💻",
    layout="wide"
)

# Title
st.title("💻 An Khang Laptop Assitant")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Cài đặt")
    api_url = st.text_input("API URL", value=API_BASE_URL)
    ws_url = st.text_input("WebSocket URL", value=WS_BASE_URL)
    
    # Choose connection type
    connection_type = st.radio(
        "Chọn loại kết nối:",
        ["REST API (/chat)", "WebSocket (/ws/chat) - Stream"],
        index=1
    )
    
    st.markdown("---")
    st.markdown("### 📋 Thông tin")
    st.info("Chatbot hỗ trợ tư vấn laptop và dịch vụ")
    
    if connection_type == "WebSocket (/ws/chat) - Stream":
        st.success("✨ Chế độ streaming real-time")
    else:
        st.info("📡 Chế độ REST API")
    
    # Test API connection
    if st.button("🔌 Kiểm tra kết nối"):
        try:
            response = requests.get(f"{api_url}/")
            if response.status_code == 200:
                st.success("✅ Kết nối thành công!")
                st.json(response.json())
            else:
                st.error(f"❌ Lỗi: {response.status_code}")
        except Exception as e:
            st.error(f"❌ Không thể kết nối: {str(e)}")

# Main chat interface
st.markdown("### 💬 Chat với AI Assistant")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Helper function for WebSocket
def websocket_chat(ws_url, query, message_placeholder):
    """Handle WebSocket communication"""
    full_response = ""
    
    try:
        # Create WebSocket connection
        ws = websocket.create_connection(f"{ws_url}/ws/chat")
        
        # Send query
        ws.send(query)
        
        # Receive messages
        while True:
            try:
                result = ws.recv()
                data = json.loads(result)
                
                msg_type = data.get("type")
                
                if msg_type == "connection":
                    continue
                elif msg_type == "start":
                    message_placeholder.info("🔄 " + data.get("message", ""))
                elif msg_type == "chunk":
                    content = data.get("content", "")
                    full_response += content
                    message_placeholder.markdown(full_response + "▌")
                elif msg_type == "end":
                    message_placeholder.markdown(full_response)
                    break
                elif msg_type == "error":
                    error_msg = "❌ " + data.get("message", "Lỗi không xác định")
                    message_placeholder.error(error_msg)
                    full_response = error_msg
                    break
                elif msg_type == "error_query_empty":
                    message_placeholder.warning("⚠️ " + data.get("message", ""))
                    break
                    
            except websocket.WebSocketConnectionClosedException:
                break
            except json.JSONDecodeError:
                continue
                
        ws.close()
        
    except Exception as e:
        error_msg = f"❌ Lỗi WebSocket: {str(e)}"
        message_placeholder.error(error_msg)
        full_response = error_msg
    
    return full_response

# Chat input
if prompt := st.chat_input("Hỏi về laptop, chính sách bảo hành, vận chuyển..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get AI response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        if connection_type == "WebSocket (/ws/chat) - Stream":
            # WebSocket streaming
            ai_response = websocket_chat(ws_url, prompt, message_placeholder)
            
            # Add to chat history
            st.session_state.messages.append({
                "role": "assistant",
                "content": ai_response
            })
            
        else:
            # REST API
            try:
                with st.spinner("Đang xử lý..."):
                    response = requests.post(
                        f"{api_url}/chat",
                        json={"query": prompt},
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        ai_response = result.get("response", "Không có câu trả lời")
                        
                        # Display response
                        message_placeholder.markdown(ai_response)
                        
                        # Add to chat history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": ai_response
                        })
                    else:
                        error_msg = f"❌ Lỗi API: {response.status_code}"
                        message_placeholder.error(error_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": error_msg
                        })
                        
            except requests.exceptions.Timeout:
                error_msg = "⏱️ Timeout: Yêu cầu mất quá nhiều thời gian"
                message_placeholder.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })
            except Exception as e:
                error_msg = f"❌ Lỗi: {str(e)}"
                message_placeholder.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

# Clear chat history button
if st.sidebar.button("🗑️ Xóa lịch sử chat"):
    st.session_state.messages = []
    st.rerun()

# Additional features in sidebar
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🧪 Test API")
    
    # Test endpoint
    test_query = st.text_input("Test query:")
    if st.button("Gửi test"):
        if test_query:
            try:
                response = requests.post(
                    f"{api_url}/test",
                    json={"query": test_query}
                )
                if response.status_code == 200:
                    st.success("✅ Success")
                    st.json(response.json())
                else:
                    st.error(f"❌ Error: {response.status_code}")
            except Exception as e:
                st.error(f"❌ {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>🤖 An Khang Laptop AI Assistant | Powered by FastAPI & Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
