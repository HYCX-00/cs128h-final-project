mod embedding;

use std::fs;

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

const MIN_WORDS: usize = 300;
const MAX_WORDS: usize = 500;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = fs::read_to_string("data/moby_dick.txt")
        .expect("Failed to read Moby-Dick");
    let cleaned = remove_gutenberg_metadata(&text);
    let novel = remove_front_matter(cleaned);
    let paragraphs = split_into_paragraphs(novel);
    let chunks = build_chunks(&paragraphs);

    println!("Total paragraphs: {}", paragraphs.len());
    println!("Total chunks: {}", chunks.len());

    for chunk in chunks.iter().take(6) {
        println!(
            "\nChunk {} | Chapter {} | {} words\n{}",
            chunk.id,
            chunk.chapter,
            chunk.text.split_whitespace().count(),
            chunk.text
        );
    }
    let embedding = embedding::embed_text(
        "How do sailors hunt whales?"
    ).await?;

    println!("Embedding dimensions: {}", embedding.len());

    println!("First 10 values:");
    for value in embedding.iter().take(10) {
        println!("{}", value);
    }

    Ok(())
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
