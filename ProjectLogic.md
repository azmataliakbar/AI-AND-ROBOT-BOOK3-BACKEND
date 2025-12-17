# Physical AI & Humanoid Robotics  
## Project Logic & Technical Architecture

---

## 1. Project Overview

This project is an **AI-powered interactive book platform** focused on **Physical AI & Humanoid Robotics**.  
It combines a modern documentation-style frontend with a **Retrieval-Augmented Generation (RAG)** backend to enable intelligent chat, semantic search, and context-aware knowledge retrieval from book content.

---

## 2. Development Strategy

### Automated Code Generation
- **Specify Plus** was used as the primary development orchestration tool.
- **Claude** was selected within Specify Plus to:
  - Auto-generate backend and frontend code
  - Design system architecture and data flow
- **Context7** was utilized to:
  - Configure Claude’s remote API key
  - Validate connectivity and response correctness

This approach ensured rapid, structured, and scalable system generation.

---

## 3. Backend Architecture (FastAPI)

### Framework
- **FastAPI** is used to implement the backend services.
- Provides high-performance REST APIs for AI interaction and content retrieval.

### Verified Endpoints
- Root health check  
