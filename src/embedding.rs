
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct EmbeddingResponse {
    embeddings: Vec<Vec<f32>>,
}

pub async fn embed_text(
    text: &str,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {

    let client = reqwest::Client::new();

    // Send the text to Ollama.
    let response = client
        .post("http://localhost:11434/api/embed")
        .json(&json!({
            "model": "nomic-embed-text",
            "input": text
        }))
        .send()
        .await?
        .error_for_status()?;

    // Convert the JSON response into a Rust struct.
    let data: EmbeddingResponse = response.json().await?;

    // Return the first embedding vector.
    data.embeddings
        .into_iter()
        .next()
        .ok_or_else(|| "No embedding returned".into())
}
