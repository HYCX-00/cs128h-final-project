use serde::{Serialize, Deserialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}


#[derive(Deserialize)]
struct ChatResponse {
    message: ChatMessage,
}

pub async fn generate(
    client: &reqwest::Client,
    messages: &[ChatMessage],
) -> Result<String, Box<dyn std::error::Error>> {
    let response = client
        .post("http://localhost:11434/api/chat")
        .json(&serde_json::json!({
            "model": "llama3.2:3b",
            "messages": messages,
            "stream": false
        }))
        .send()
        .await?
        .error_for_status()?;

    let data: ChatResponse = response.json().await?;

    Ok(data.message.content)
}
