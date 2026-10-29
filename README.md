# cs128h-final-project

> **CS 128 Honors — Final Project Proposal**  
> **Group name:** the Pequod 
> **Group members and NetIDs:** Mohan Du - mohandu2, Yihui Tong - ytong

## Project Introduction

We will build **Moby Dialog**, a command-line chatbot written in Rust that lets users converse with a fictional nineteenth-century whaling captain. Using Herman Melville's *Moby-Dick*, the chatbot will retrieve information about whaling and examples of maritime literary language, then combine them with the user's question to generate a response. We chose this project to practice advanced Rust while exploring natural language processing and retrieval-augmented generation (RAG). We hope to utilize NLP methods of 

Instead of asking an LLM to improvise from a character prompt alone, our Rust program retrieves passages from the novel and includes them in the context used to generate each response. This will make sure that the style stays consisent, as well as the whaleling knowlege, so the model will not generate wildly different responses for similar prompts.

## Technical Overview

### 1\. Corpus Processing and Indexing

We will parse *Moby-Dick*, remove unrelated metadata, divide the text into passages, and store each passage with an ID and chapter information. We will designate selected passages as knowledge, style.

### 2\. Embeddings and Semantic Retrieval

We will use a **pretrained embedding model** to convert passages into numerical vectors and save the vectors alongside passage metadata. When a user asks a question, we will embed the question using the same model and implement **cosine-similarity ranking in Rust** to find the top relevant knowledge passages. We will use a **pretrained embedding model** because embedding the dialouge requires advanced ML and substantial training data, which is too much for the scope of this project.

Unlike keyword matching, this should retrieve passages related by meaning even when they use different words, funtioning as a search engine.

A small set of curated style passages will provide examples of the captain's desired register.

### 3\. RAG Dialogue Generation

For each question, the Rust program will:

1. Embed the question and retrieve relevant *Moby-Dick* knowledge passages.
2. Select stylistic examples from the same corpus.
3. Build a prompt combining the **question + knowledge passages + style examples + fictional captain profile**.
4. Send the prompt to a pretrained LLM through a local service or API, then display the generated reply.

**Pipeline:**

`User question → Embedding → Vector similarity search → Knowledge + style selection → Rust prompt builder → LLM → Captain's response`

We are **not training an LLM from scratch**. Our main implementation work is the Rust corpus/indexing pipeline, retrieval algorithms, prompt construction, conversational interface, and model integration.

The project will use:

* **Structs and enums** to represent passages and messages.
* **Ownership, borrowing, and lifetimes** to manage text without unnecessary copying.
* **Traits and generics** to support interchangeable keyword and embedding retrievers.
* **Collections and sorting** for search algorithms.
* **Serialization and file I/O** for persistent indexes.
* **Async/await, HTTP, and `Result`-based error handling** to communicate with models reliably.

## Checkpoint Goals

* **Checkpoint 1:** Working text parser, passage storage, keyword search, and basic CLI.
* **Checkpoint 2:** Prompt builder, LLM connection, and working question-to-response pipeline.
* **Final:** Polished interactive chatbot, tests, documentation (`RUN.md`), and a short demonstration. **Stretch:** Semantic embeddings and improved style selection.

## Possible Challenges

Distinguishing factual descriptions from literary dialogue; making retrieved text improve answers; integrating an LLM reliably in Rust; managing scope and dependency setup. 

## References and Data Sources
- Herman Melville, *Moby-Dick; or, The Whale* (1851), Project Gutenberg: https://www.gutenberg.org/ebooks/2701 — primary literary/style corpus (public domain in the United States; retain attribution and relevant distribution notices).
- Ollama API documentation: https://docs.ollama.com/api — candidate interface for local model inference/embeddings.
- The Rust Programming Language: https://doc.rust-lang.org/book/
