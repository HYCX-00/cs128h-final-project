mod embedding;
mod chat;

use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::{Duration, SystemTime};

#[derive(Debug)]
struct Passage {
    id: usize,
    chapter: usize,
    text: String,
}

#[derive(Debug)]
struct Chunk {
    id: usize,
    chapter: usize,
    text: String,
}

#[derive(Serialize, Deserialize)]
struct IndexedChunk {
    id: usize,
    chapter: usize,
    text: String,
    embedding: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
struct EmbeddingIndex {
    version: u32,
    model: String,
    chunks: Vec<IndexedChunk>,
}

impl EmbeddingIndex {
    fn matches_corpus(&self, chunks: &[Chunk]) -> bool {
        self.version == INDEX_VERSION
            && self.model == embedding::MODEL
            && self.chunks.len() == chunks.len()
            && self.chunks.iter().zip(chunks).all(|(indexed, chunk)| {
                indexed.id == chunk.id
                    && indexed.chapter == chunk.chapter
                    && indexed.text == chunk.text
            })
            && self.has_valid_embeddings()
    }

    fn has_valid_embeddings(&self) -> bool {
        let Some(first) = self.chunks.first() else {
            return false;
        };
        let dimensions = first.embedding.len();
        self.chunks.iter().all(|chunk| {
            chunk.embedding.len() == dimensions
                && chunk.embedding.iter().all(|value| value.is_finite())
                && chunk.embedding.iter().any(|&value| value != 0.0)
        })
    }
}

const MIN_WORDS: usize = 300;
const MAX_WORDS: usize = 500;
const INDEX_PATH: &str = "target/moby-dick-index.json";
// Bump this when the saved format or the document embedding input changes.
const INDEX_VERSION: u32 = 1;
const EMBEDDING_BATCH_SIZE: usize = 16;
const DEMO_QUERY: &str = "How do sailors hunt whales?";
const TOP_K: usize = 5;

// Set to true to also print a plain, no-RAG answer for comparison.
const SHOW_BASELINE: bool = false;
// Where Ahab's voice is learned from: (chapter, words to skip, words to take).
// Chapter 37 ("Sunset") is Ahab alone, thinking aloud. Chapter 36 ("The Quarter-Deck")
// has his speech to the crew. Check the printed "Style sample" and adjust if it
// does not sound like him.
const STYLE_SOURCES: &[(usize, usize, usize)] = &[(37, 0, 170), (36, 200, 120)];
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let text = fs::read_to_string("data/moby_dick.txt")
        .expect("Failed to read Moby-Dick");
    let cleaned = remove_gutenberg_metadata(&text);
    let novel = remove_front_matter(cleaned);
    let paragraphs = split_into_paragraphs(novel);
    let chunks = build_chunks(&paragraphs);

    println!("Total paragraphs: {}", paragraphs.len());
    println!("Total chunks: {}", chunks.len());
    // Two model calls now run back to back, so allow more time.
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;
    let messages = vec![
        chat::ChatMessage {
            role: "system".to_string(),
            content: "You are a fictional nineteenth-century whaling captain aboard the Pequod. Speak like an experienced sailor.".to_string(),
        },
        chat::ChatMessage {
            role: "user".to_string(),
            content: "Captain, how do sailors hunt whales?".to_string(),
        },
    ];
    
    let index = load_or_build_index(Path::new(INDEX_PATH), chunks, &client).await?;

    println!("\nQuestion: {DEMO_QUERY}");
    let query = format!("search_query: {DEMO_QUERY}");
    let query_vector = embedding::embed_text(&client, query).await?;

    let mut ranked_chunks = Vec::with_capacity(index.chunks.len());
    for chunk in &index.chunks {
        let score = cosine_similarity(&query_vector, &chunk.embedding).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Cannot compare the query embedding with chunk {}", chunk.id),
            )
        })?;
        ranked_chunks.push((score, chunk));
    }

    ranked_chunks.sort_by(|(left, _), (right, _)| right.total_cmp(left));
    for (rank, (score, chunk)) in ranked_chunks.iter().take(TOP_K).enumerate() {
        println!(
            "\n#{} | Similarity: {:.4} | Chapter {} | Chunk {}\n{}",
            rank + 1,
            score,
            chunk.chapter,
            chunk.id,
            chunk.text
        );
    }

    // KNOWLEDGE: every one of the top-K chunks.
    let knowledge = ranked_chunks
        .iter()
        .take(TOP_K)
        .map(|(_, chunk)| {
            format!(
                "[Chapter {}, Chunk {}]\n{}",
                chunk.chapter, chunk.id, chunk.text
            )
        })
        .collect::<Vec<String>>()
        .join("\n\n");

    // STEP 1: boil the passages down to plain, neutral facts. The writing step
    // never sees Melville's wording of them, so it has nothing to copy.
    let notes = distill_facts(&client, &knowledge, DEMO_QUERY).await?;
    println!("\n--- Fact notes (step 1) ---\n{notes}");

    // STYLE: excerpts of Ahab's own speech, cleaned of stage directions.
    let style = ahab_voice_sample(&index);
    if style.is_empty() {
        return Err("Could not build a style sample. Check STYLE_SOURCES.".into());
    }
    println!("\n--- Style sample ---\n{style}");

    // STEP 2: Ahab answers from the notes only.
    let answer = write_as_ahab(&client, &notes, &style, DEMO_QUERY).await?;

    println!("\n=== Ahab's RAG Response ===\n");
    println!("{answer}");

    println!("\n--- Retrieved Sources ---");
    for (_, chunk) in ranked_chunks.iter().take(TOP_K) {
        println!("Chapter {} | Chunk {}", chunk.chapter, chunk.id);
    }
    Ok(())
}


/// Step 1: extract the facts the passages contain, with no narrative and no borrowed phrasing.
async fn distill_facts(
    client: &reqwest::Client,
    passages: &str,
    question: &str,
) -> Result<String, Box<dyn Error>> {
    let messages = vec![
        chat::ChatMessage::system(
            "You are a precise research assistant. You read passages from a novel and \
             extract plain facts. You never narrate, never quote, and never copy the \
             author's phrasing.",
        ),
        chat::ChatMessage::user(format!(
            "QUESTION:\n{question}\n\n\
             PASSAGES:\n{passages}\n\n\
             List 6 to 10 facts from the passages that help answer the question.\n\
             Rules:\n\
             - One short, plain sentence per fact, as a bullet starting with \"- \".\n\
             - Put every fact in your own modern, neutral words.\n\
             - Prefer concrete details: equipment, crew roles, the order of steps, dangers.\n\
             - Skip anything that does not help answer the question.\n\
             - No quotes, no character names, no dialogue."
        )),
    ];

    // Low temperature: this step should be faithful, not creative.
    chat::generate(client, &messages, 0.2).await
}

/// Step 2: Ahab explains the facts in his own voice.
async fn write_as_ahab(
    client: &reqwest::Client,
    notes: &str,
    style: &str,
    question: &str,
) -> Result<String, Box<dyn Error>> {
    let system = format!(
        "You are Captain Ahab, master of the whaling ship Pequod: grim, commanding and \
         scripture-haunted, with forty years of hunting whales behind you. A man on your \
         quarter-deck has asked you a question, and you answer as Ahab would, with iron \
         authority, fierce metaphors, and long rolling sentences full of Old Testament \
         and Shakespearean cadence.\n\n\
         VOICE REFERENCE (excerpts of Ahab's own speech and thought). They show HOW you \
         speak and nothing else. Never reuse their sentences, their opening lines, or \
         their subject matter:\n\n\
         {style}\n\n\
         RULES:\n\
         - Answer the question that was asked, plainly and in order, using only the FACTS \
         you are given. Every fact must come across accurately; invent no procedures.\n\
         - Explain the practice in the present tense (\"we lower the boats...\"), speaking \
         to the listener as \"you\". Do not recount one particular voyage or morning.\n\
         - Put every fact in your own words; do not repeat the wording of the facts or of \
         the voice reference.\n\
         - You may allude to the white whale or your own obsession once, briefly. The \
         answer must stay about how whales are hunted.\n\
         - No stage directions, no parentheses, no headings, no lists, no quoted dialogue.\n\
         - Three or four paragraphs, about 250 words."
    );

    let messages = vec![
        chat::ChatMessage::system(system),
        chat::ChatMessage::user(format!(
            "FACTS:\n{notes}\n\nQUESTION:\n{question}\n\nAnswer as Captain Ahab."
        )),
    ];

    // Higher temperature: this is the step that gives the answer its voice.
    chat::generate(client, &messages, 0.85).await
}

/// Builds Ahab's voice sample from the chapters listed in STYLE_SOURCES.
fn ahab_voice_sample(index: &EmbeddingIndex) -> String {
    STYLE_SOURCES
        .iter()
        .map(|&(chapter, skip, take)| {
            let raw = index
                .chunks
                .iter()
                .filter(|chunk| chunk.chapter == chapter)
                .map(|chunk| chunk.text.as_str())
                .collect::<Vec<&str>>()
                .join(" ");
            excerpt(&strip_stage_directions(&raw), skip, take)
        })
        .filter(|sample| !sample.is_empty())
        .collect::<Vec<String>>()
        .join("\n\n")
}

/// Removes Gutenberg-style stage directions like "(_Enter Ahab: Then, all._)"
/// and the underscores used for italics.
fn strip_stage_directions(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find("(_") {
        out.push_str(&rest[..start]);
        match rest[start..].find("_)") {
            Some(end) => rest = &rest[start + end + 2..],
            None => {
                // Unterminated marker: keep the remainder as it is.
                out.push_str(&rest[start..]);
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);

    out.replace('_', "")
}
/// Takes roughly `take` words. The excerpt begins at a sentence start (the first one
/// at or after `skip` words, or the very first word when `skip` is 0) and ends on a
/// sentence end.
fn excerpt(text: &str, skip: usize, take: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();

    let start = if skip == 0 {
        0
    } else {
        (skip..words.len())
            .find(|&i| is_sentence_end(words[i - 1]))
            .unwrap_or(0)
    };
    let limit = (start + take).min(words.len());
    let end = (start + (take / 2).max(1)..=limit)
        .rev()
        .find(|&cut| is_sentence_end(words[cut - 1]))
        .unwrap_or(limit);

    words[start..end].join(" ")
}

async fn load_or_build_index(
    path: &Path,
    chunks: Vec<Chunk>,
    client: &reqwest::Client,
) -> Result<EmbeddingIndex, Box<dyn Error>> {
    if chunks.is_empty() {
        return Err("No chunks were found in Moby-Dick".into());
    }

    match fs::read(path) {
        Ok(contents) => {
            if let Ok(index) = serde_json::from_slice::<EmbeddingIndex>(&contents) {
                if index.matches_corpus(&chunks) {
                    println!(
                        "Loaded {} cached chunk embeddings from {}",
                        index.chunks.len(),
                        path.display()
                    );
                    return Ok(index);
                }
            }
            println!("The saved index is outdated or invalid. Rebuilding it.");
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    let index = build_index(chunks, client).await?;
    save_index(path, &index)?;
    println!(
        "Saved {} chunk embeddings to {}",
        index.chunks.len(),
        path.display()
    );
    Ok(index)
}

async fn build_index(
    chunks: Vec<Chunk>,
    client: &reqwest::Client,
) -> Result<EmbeddingIndex, Box<dyn Error>> {
    let total = chunks.len();
    let mut indexed_chunks = Vec::with_capacity(total);
    let mut remaining_chunks = chunks.into_iter();

    while remaining_chunks.len() > 0 {
        let batch: Vec<Chunk> = remaining_chunks.by_ref().take(EMBEDDING_BATCH_SIZE).collect();
        let documents: Vec<String> = batch
            .iter()
            .map(|chunk| format!("search_document: {}", chunk.text))
            .collect();
        let embeddings = embedding::embed_texts(client, &documents).await?;

        for (chunk, embedding) in batch.into_iter().zip(embeddings) {
            indexed_chunks.push(IndexedChunk {
                id: chunk.id,
                chapter: chunk.chapter,
                text: chunk.text,
                embedding,
            });
        }
        println!("Embedded {}/{} chunks", indexed_chunks.len(), total);
    }

    let index = EmbeddingIndex {
        version: INDEX_VERSION,
        model: embedding::MODEL.to_owned(),
        chunks: indexed_chunks,
    };
    if !index.has_valid_embeddings() {
        return Err("Ollama returned invalid or mismatched chunk embeddings".into());
    }
    Ok(index)
}

fn save_index(path: &Path, index: &EmbeddingIndex) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let timestamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_nanos();
    let temporary_path = path.with_extension(format!("{}.{}.tmp", std::process::id(), timestamp));
    let temporary_file = File::options()
        .write(true)
        .create_new(true)
        .open(&temporary_path)?;

    // Replace the cache only after the complete index has been written.
    let result = (|| -> Result<(), Box<dyn Error>> {
        let mut writer = BufWriter::new(temporary_file);
        serde_json::to_writer(&mut writer, index)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        fs::rename(&temporary_path, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    result
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> Option<f64> {
    if left.len() != right.len() {
        return None;
    }

    let mut dot_product = 0.0;
    let mut left_length_squared = 0.0;
    let mut right_length_squared = 0.0;
    for (&left_value, &right_value) in left.iter().zip(right) {
        let left_value = f64::from(left_value);
        let right_value = f64::from(right_value);
        dot_product += left_value * right_value;
        left_length_squared += left_value * left_value;
        right_length_squared += right_value * right_value;
    }

    let length_product = left_length_squared.sqrt() * right_length_squared.sqrt();
    if length_product == 0.0 || !length_product.is_finite() {
        return None;
    }

    Some(dot_product / length_product)
}

fn remove_gutenberg_metadata(text: &str) -> &str {
    let start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK";
    let end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK";

    let start = text.find(start_marker)
        .and_then(|index| text[index..].find('\n').map(|offset| index + offset + 1))
        .unwrap_or(0);

    let end = text.find(end_marker).unwrap_or(text.len());

    &text[start..end]
}

fn remove_front_matter(text: &str) -> &str {
    let marker = "Call me Ishmael.";
    let start = text.find(marker)
        .expect("Could not find the beginning of the novel");

    &text[start..]
}

fn split_into_paragraphs(text: &str) -> Vec<Passage> {
    let mut passages = Vec::new();
    let mut current = String::new();

    let mut chapter = 1;

    for line in text.lines() {
        let line = line.trim();

        // Check whether this line starts a new chapter.
        if let Some(new_chapter) = parse_chapter_number(line) {
            // Save the previous chapter's last paragraph.
            save_paragraph(&mut passages, &mut current, chapter);

            // Update the chapter number.
            chapter = new_chapter;
            continue;
        }

        // An empty line means the paragraph has ended.
        if line.is_empty() {
            save_paragraph(&mut passages, &mut current, chapter);
        } else {
            if !current.is_empty() {
                current.push(' ');
            }

            current.push_str(line);
        }
    }

    // Save the final paragraph.
    save_paragraph(&mut passages, &mut current, chapter);

    passages
}

fn save_paragraph(
    passages: &mut Vec<Passage>,
    current: &mut String,
    chapter: usize,
) {
    if !current.is_empty() {
        passages.push(Passage {
            id: passages.len(),
            chapter,
            text: std::mem::take(current),
        });
    }
}

fn parse_chapter_number(line: &str) -> Option<usize> {
    let rest = line.strip_prefix("CHAPTER ")?;
    let number = rest.split('.').next()?;

    number.trim().parse::<usize>().ok()
}

fn build_chunks(paragraphs: &[Passage]) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut words: Vec<&str> = Vec::new();

    let mut chapter = match paragraphs.first() {
        Some(paragraph) => paragraph.chapter,
        None => return chunks,
    };

    // Paragraphs are already in book order.
    for paragraph in paragraphs {
        if paragraph.chapter != chapter {
            save_chapter_chunks(&mut chunks, &words, chapter);
            words.clear();
            chapter = paragraph.chapter;
        }

        words.extend(paragraph.text.split_whitespace());
    }

    save_chapter_chunks(&mut chunks, &words, chapter);
    chunks
}

fn save_chapter_chunks(chunks: &mut Vec<Chunk>, words: &[&str], chapter: usize) {
    let mut start = 0;

    while start < words.len() {
        let mut end = (start + MAX_WORDS).min(words.len());

        if words.len() - start > MAX_WORDS {
            // Prefer a sentence ending between 300 and 500 words.
            // If none exists, split at 500 words.
            for cut in (start + MIN_WORDS..=end).rev() {
                if is_sentence_end(words[cut - 1]) {
                    end = cut;
                    break;
                }
            }
        }

        chunks.push(Chunk {
            id: chunks.len(),
            chapter,
            text: words[start..end].join(" "),
        });

        start = end;
    }
}

fn is_sentence_end(word: &str) -> bool {
    let word = word.trim_end_matches(|ch: char| {
        matches!(ch, '\"' | '\'' | '”' | '’' | ')' | ']' | '}')
    });
    word.ends_with('.') || word.ends_with('!') || word.ends_with('?')
}
