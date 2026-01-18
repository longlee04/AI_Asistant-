from fastapi import FastAPI, HTTPException, WebSocket
from src.agent.graphs import FinalGraph, RAGGraph
from pydantic import BaseModel
from typing import Optional

app = FastAPI()

final_graph = FinalGraph()
final_executor = final_graph.implement_graph()
# rag_graph = RAGGraph()
# rag_executor = rag_graph.implement_graph()

class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    session_id: Optional[str] = None

@app.get("/")
async def root():
    return {
        "message" : "Welcome to An Khang laptop"
    }

@app.post("/chat", response_model= ChatResponse)
async def chat(request: ChatRequest):
    try:
        results = await final_executor.ainvoke({
            "query": request.query
            # "need_rewrite": True
        })
        reponse = results["subquery_answers"].get("extras", "Không có câu trả lời")
        print(f"response type : {type(reponse)}")
        for r in reponse:
            print()
        
        return ChatResponse(response=reponse)
    except Exception as e:
        raise HTTPException(status_code= 500, detail= str(e))
    
@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    
    try:
        # Gửi thông báo kết nối thành công
        await websocket.send_json({
            "type": "connection",
            "message": "Đã kết nối thành công!"
        })
        
        # Nhận tin nhắn từ client (chỉ 1 lần cho mỗi connection)
        query = await websocket.receive_text()
        
        if not query.strip():
            await websocket.send_json({
                "type": "error_query_empty",
                "message": "Vui lòng nhập câu hỏi!"
            })
            return
        
        # Gửi tín hiệu bắt đầu xử lý
        await websocket.send_json({
            "type": "start",
            "message": "Đang xử lý..."
        })
        
        try:
            # Stream response từ RAG graph
            full_response = ""
            async for event in final_executor.astream_events({
                "query": query
            }, version= "v2"):
                kind = event["event"]
                metadata = event["metadata"]
                node = metadata.get("langgraph_node")

                if kind == "on_chat_model_stream" and node == "final_generate_node" :
                    content_ele = event["data"]["chunk"].content
                    if content_ele:
                        # context = content_ele[0]["text"]
                        full_response += content_ele
                        await websocket.send_json({
                            "type": "chunk",
                            "content": content_ele
                        })
            
            # Nếu không có streaming, dùng invoke
            if not full_response:
                # results = await final_executor.ainvoke({
                #     "query": query,
                #     "need_rewrite": True
                # })
                # full_response = results["subquery_answers"].get("extras", "Không có câu trả lời")
                await websocket.send_json({
                    "type": "chunk",
                    "content": "lỗi không có response từ streaming"
                })
            
            # Gửi tín hiệu kết thúc
            await websocket.send_json({
                "type": "end",
                "message": "Hoàn thành!",
                "full_response": full_response
            })
            
        except Exception as e:
            await websocket.send_json({
                "type": "error",
                "message": f"Lỗi xử lý: {str(e)}"
            })
                
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        # Đóng connection sau khi xử lý xong
        try:
            await websocket.close()
        except:
            pass


@app.post("/test", response_model= ChatResponse)
async def test(request: ChatRequest):
    query = request.query
    new_query = query.upper() + "em chao anh duc"
    return ChatResponse(response= new_query)

