const input = document.getElementById("input");
const wordCountEl = document.getElementById("wordCount");
const charCountEl = document.getElementById("charCount");
const sentenceCountEl = document.getElementById("sentenceCount");
const readingTimeEl = document.getElementById("readingTime");
const avgWordLenEl = document.getElementById("avgWordLen");
const topWordsEl = document.getElementById("topWords");

const WORDS_PER_MINUTE = 200;
const STOPWORDS = new Set([
  "the", "a", "an", "and", "or", "of", "to", "in", "on", "is", "it", "that",
  "for", "with", "as", "was", "at", "by", "this", "be", "are",
  "і", "й", "та", "але", "або", "не", "на", "з", "у", "в", "до", "що",
  "як", "це", "для", "за", "від", "то", "так",
]);

function analyze(text) {
  const trimmed = text.trim();
  const words = trimmed.length ? trimmed.match(/[\p{L}\p{N}']+/gu) || [] : [];
  const sentences = trimmed.length ? trimmed.split(/[.!?]+/).filter((s) => s.trim().length > 0) : [];

  const totalChars = trimmed.length;
  const totalWordChars = words.reduce((sum, w) => sum + w.length, 0);
  const avgWordLen = words.length ? totalWordChars / words.length : 0;
  const readingMinutes = words.length / WORDS_PER_MINUTE;

  const freq = new Map();
  for (const w of words) {
    const key = w.toLowerCase();
    if (STOPWORDS.has(key)) continue;
    freq.set(key, (freq.get(key) || 0) + 1);
  }
  const topWords = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);

  return {
    wordCount: words.length,
    charCount: totalChars,
    sentenceCount: sentences.length,
    readingMinutes,
    avgWordLen,
    topWords,
  };
}

function render() {
  const { wordCount, charCount, sentenceCount, readingMinutes, avgWordLen, topWords } = analyze(input.value);

  wordCountEl.textContent = wordCount.toLocaleString();
  charCountEl.textContent = charCount.toLocaleString();
  sentenceCountEl.textContent = sentenceCount.toLocaleString();
  readingTimeEl.textContent = readingMinutes < 1 && wordCount > 0
    ? "<1"
    : Math.round(readingMinutes).toLocaleString();
  avgWordLenEl.textContent = avgWordLen ? avgWordLen.toFixed(1) : "0";

  topWordsEl.innerHTML = "";
  if (topWords.length === 0) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "Введіть текст, щоб побачити найчастіші слова.";
    topWordsEl.appendChild(li);
    return;
  }

  const maxCount = topWords[0][1];
  for (const [word, count] of topWords) {
    const li = document.createElement("li");
    li.className = "word-row";

    const name = document.createElement("span");
    name.className = "word-name";
    name.textContent = word;

    const track = document.createElement("span");
    track.className = "word-bar-track";
    const fill = document.createElement("span");
    fill.className = "word-bar-fill";
    fill.style.width = `${(count / maxCount) * 100}%`;
    track.appendChild(fill);

    const countEl = document.createElement("span");
    countEl.className = "word-count";
    countEl.textContent = count;

    li.append(name, track, countEl);
    topWordsEl.appendChild(li);
  }
}

input.addEventListener("input", render);
render();
