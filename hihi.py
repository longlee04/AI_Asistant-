from src.agent.graphs import RAGGraph
import asyncio

if __name__ == "__main__":
    async def main():
        rag_graph = RAGGraph()
        rag_executor = rag_graph.implemet_graph()
        query = "Làm thế nào để bảo hành laptop?"
        results = await rag_executor.ainvoke({
            "query": query,
            "need_rewrite": True
        })
        print(results)
    
    asyncio.run(main())