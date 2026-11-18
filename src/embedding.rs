use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use std::error::Error;

pub const MODEL: &str = "nomic-embed-text";

#[derive(Deserialize)]
struct EmbeddingResponse {
    embeddings: Vec<Vec<f32>>,
}

pub async fn embed_text(
    client: &Client,
    text: String,
) -> Result<Vec<f32>, Box<dyn Error>> {
    embed_texts(client, &[text])
        .await?
        .into_iter()
        .next()
        .ok_or_else(|| "Ollama returned no query embedding".into())
}

pub async fn embed_texts(
    client: &Client,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    let response = client
        .post("http://localhost:11434/api/embed")
        .json(&json!({
            "model": MODEL,
            "input": texts,
            "truncate": false,
        }))
        .send()
        .await?;
    let status = response.status();
    if !status.is_success() {
        let detail = response.text().await?;
        return Err(format!("Ollama embedding request failed ({status}): {detail}").into());
    }

    let result: EmbeddingResponse = response.json().await?;
    if result.embeddings.len() != texts.len() {
        return Err(format!(
            "Ollama returned {} embeddings for {} inputs",
            result.embeddings.len(),
            texts.len()
        )
        .into());
    }
    Ok(result.embeddings)
}
