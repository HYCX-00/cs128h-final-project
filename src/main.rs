use std::fs;

fn main() {
    // Read the entire book into a String.
    let text = fs::read_to_string("data/moby_dick.txt")
        .expect("Failed to read Moby-Dick");
    let cleaned = remove_gutenberg_metadata(&text);
    let novel = remove_front_matter(cleaned);

    let preview: String = novel.chars().take(300).collect();

    println!("Novel preview:\n{}", preview);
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

    match text.find(marker) {
        Some(index) => &text[index..],
        None => text,
    }
}
