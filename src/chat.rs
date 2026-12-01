use serde::{Serialize, Deserialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }
}

#[derive(Deserialize)]
struct ChatResponse {
    message: ChatMessage,
}

/// `temperature`: low (~0.2) for faithful extraction, higher (~0.85) for creative writing.
pub async fn generate(
    client: &reqwest::Client,
    messages: &[ChatMessage],
    temperature: f32,
) -> Result<String, Box<dyn std::error::Error>> {
    let response = client
        .post("http://localhost:11434/api/chat")
        .json(&serde_json::json!({
            "model": "llama3.2:3b",
            "messages": messages,
            "stream": false,
            "options": {
                // Five 300-500 word chunks do not fit in Ollama's default context window,
                // so without this the prompt is silently truncated.
                "num_ctx": 8192,
                "temperature": temperature,
                "top_p": 0.9,
                // Discourages the model from echoing phrases it has just read.
                "repeat_penalty": 1.15
            }
        }))
        .send()
        .await?
        .error_for_status()?;

    let data: ChatResponse = response.json().await?;

    Ok(data.message.content)
}
