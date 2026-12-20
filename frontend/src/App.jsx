import { useEffect, useRef, useState } from "react";
import {
  Search,
  Zap,
  FileText,
  MessageSquare,
  UploadCloud,
  Sparkles,
  Check,
  Copy,
  X,
  AlertTriangle,
  Send,
  Trophy,
  Clock,
  Database,
  ChevronDown,
  ChevronUp,
  RotateCcw,
  User,
  Bot,
  Calendar,
  Layers,
  SlidersHorizontal,
  Cpu,
  BookOpen,
} from "lucide-react";

const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000")
  .trim()
  .replace(/\/+$/, "")
  .trim();

async function fetchWithTimeout(url, options = {}, timeoutMs = 90000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("Request timed out. The server may be waking up—please try again.", { cause: err });
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function extractApiError(response, fallbackMsg) {
  const errorData = await response.json().catch(() => ({}));
  if (response.status === 404 && errorData.detail?.includes("not found")) {
    return "This paper session expired after a cloud server restart. Please re-upload your PDF or re-import from arXiv.";
  }
  return errorData.detail || fallbackMsg;
}

function App() {
  const [searchQuery, setSearchQuery] = useState("");
  const [lastSearchedQuery, setLastSearchedQuery] = useState("");
  const [arxivFallbackUsed, setArxivFallbackUsed] = useState(false);
  const [arxivLoading, setArxivLoading] = useState(false);
  const [arxivResults, setArxivResults] = useState([]);
  const [arxivError, setArxivError] = useState("");

  const fileInputRef = useRef(null);
  const searchInputRef = useRef(null);
  const workspaceRef = useRef(null);
  const promptCardRef = useRef(null);
  const chatEndRef = useRef(null);
  const paperSessionRef = useRef(0);

  const [uploadLoading, setUploadLoading] = useState(false);
  const [uploadStageText, setUploadStageText] = useState("Processing PDF...");
  const [uploadedPaper, setUploadedPaper] = useState(null);
  const [pendingActionPrompt, setPendingActionPrompt] = useState(null);
  const [uploadError, setUploadError] = useState("");
  const [showPreprocessedDetails, setShowPreprocessedDetails] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [copiedId, setCopiedId] = useState(null);

  // Active Tool Mode: 'compare' | 'single' | 'chat'
  const [activeToolMode, setActiveToolMode] = useState("compare");

  // Single Model state
  const [singleModel, setSingleModel] = useState("flan-t5");
  const [singleSummarizing, setSingleSummarizing] = useState(false);
  const [singleSummaryResult, setSingleSummaryResult] = useState(null);
  const [singleSummaryError, setSingleSummaryError] = useState("");

  // Comparison state
  const [modelSummarizing, setModelSummarizing] = useState(false);
  const [modelComparisonResult, setModelComparisonResult] = useState(null);
  const [summaryError, setSummaryError] = useState("");

  // Chatbot Q&A state
  const [chatInput, setChatInput] = useState("");
  const [chatMessages, setChatMessages] = useState([]);
  const messageIdRef = useRef(1);
  const toastTimerRef = useRef(null);
  const copiedTimerRef = useRef(null);
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState("");

  // Toast notification state
  const [toastMessage, setToastMessage] = useState("");
  const [backendStatus, setBackendStatus] = useState("Waking Cloud Engine (~30s)...");
  const [isBackendOnline, setIsBackendOnline] = useState(false);

  const pingBackendHealth = async () => {
    try {
      const res = await fetchWithTimeout(`${API_BASE}/health`, {}, 65000);
      if (!res.ok) return false;
      const data = await res.json();
      if (data?.status === "healthy") {
        setBackendStatus("System Online ✦ AI Engine Active");
        setIsBackendOnline(true);
        return true;
      }
    } catch {
      // handled by caller
    }
    setBackendStatus("Waking Cloud Engine (~30s)...");
    setIsBackendOnline(false);
    return false;
  };

  useEffect(() => {
    document.title = "ResearchS — AI-Powered Academic Research Assistant";
    let isMounted = true;
    let retryTimer = null;

    const checkHealth = async () => {
      try {
        const res = await fetchWithTimeout(`${API_BASE}/health`, {}, 65000);
        const data = res.ok ? await res.json() : null;
        if (isMounted && data?.status === "healthy") {
          setBackendStatus("System Online ✦ AI Engine Active");
          setIsBackendOnline(true);
          return;
        }
      } catch {
        // retry sequentially while backend wakes up
      }
      if (isMounted) {
        setBackendStatus("Waking Cloud Engine (~30s)...");
        setIsBackendOnline(false);
        retryTimer = setTimeout(checkHealth, 3500);
      }
    };

    checkHealth();

    return () => {
      isMounted = false;
      if (retryTimer) clearTimeout(retryTimer);
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
    };
  }, []);

  // Smooth scroll to bottom of chat when messages update
  useEffect(() => {
    if (activeToolMode === "chat") {
      chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [chatMessages, chatLoading, activeToolMode]);

  const showToast = (msg) => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    setToastMessage(msg);
    toastTimerRef.current = setTimeout(() => setToastMessage(""), 2500);
  };

  const handleCopyText = (text, label, id = null) => {
    if (!text) return;
    if (id) {
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
      setCopiedId(id);
      copiedTimerRef.current = setTimeout(() => setCopiedId(null), 2000);
    }
    if (navigator?.clipboard?.writeText) {
      navigator.clipboard.writeText(text)
        .then(() => showToast(`✓ ${label} copied to clipboard!`))
        .catch(() => showToast(`Unable to access clipboard.`));
    } else {
      showToast("Clipboard API unavailable in this browser.");
    }
  };

  // Helper to prompt user explicitly when no paper is loaded (never auto-loads demo paper)
  const requirePaperOrPrompt = (mode, label) => {
    if (uploadedPaper && uploadedPaper.saved_filename) {
      return uploadedPaper;
    }
    setPendingActionPrompt({ mode, label });
    showToast("Please upload a PDF, search arXiv, or click Demo Paper first.");
    setTimeout(() => {
      promptCardRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 80);
    return null;
  };

  // Explicit Demo Paper Loader (only runs when user clicks "Demo Paper")
  const loadDemoPaperExplicit = async () => {
    const sessionId = ++paperSessionRef.current;
    setUploadLoading(true);
    setUploadStageText("Loading demo research paper...");
    setUploadError("");
    try {
      const response = await fetchWithTimeout(`${API_BASE}/sample-paper`, {}, 65000);
      if (!response.ok) {
        throw new Error("Could not load sample research paper from server.");
      }
      const data = await response.json();
      if (paperSessionRef.current !== sessionId) return null;
      setUploadedPaper(data);
      setPendingActionPrompt(null);
      return data;
    } catch (err) {
      if (paperSessionRef.current === sessionId) {
        setUploadError(err.message || "Failed to load sample paper.");
      }
      throw err;
    } finally {
      if (paperSessionRef.current === sessionId) {
        setUploadLoading(false);
      }
    }
  };

  // 1. Real arXiv Search Handler
  const handleSearch = async () => {
    const cleaned = searchQuery.trim();
    if (cleaned.length < 2) {
      setArxivError("Please enter at least 2 characters to search arXiv (e.g. 'Transformers').");
      searchInputRef.current?.focus();
      return;
    }

    setArxivLoading(true);
    setArxivError("");
    setArxivResults([]);
    setArxivFallbackUsed(false);

    try {
      const response = await fetchWithTimeout(
        `${API_BASE}/search-arxiv?query=${encodeURIComponent(cleaned)}`,
        {},
        65000
      );
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || "Failed to fetch research papers from arXiv.");
      }
      const data = await response.json();
      setLastSearchedQuery(data.query || cleaned);
      setArxivFallbackUsed(Boolean(data.fallback_used));
      setArxivResults(data.papers || []);
    } catch (err) {
      setArxivError(err.message || "Failed to search arXiv. Ensure backend is running.");
    } finally {
      setArxivLoading(false);
    }
  };

  // 2. Select & Import arXiv Paper (Directly Analyzes That Specific Paper)
  const handleSelectArxivPaper = async (paper, mode = "compare") => {
    const sessionId = ++paperSessionRef.current;
    setUploadLoading(true);
    setUploadStageText("Importing arXiv paper and preprocessing text...");
    setUploadError("");
    setArxivError("");
    showToast(`Importing paper: "${(paper.title || "Paper").slice(0, 32)}..."`);

    try {
      const response = await fetchWithTimeout(`${API_BASE}/import-arxiv-paper`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: paper.title,
          summary: paper.summary,
          authors: paper.authors,
          published: paper.published,
          arxiv_id: paper.arxiv_id,
        }),
      }, 65000);

      if (!response.ok) {
        throw new Error(await extractApiError(response, "Failed to import arXiv paper."));
      }

      const importedPaper = await response.json();
      if (paperSessionRef.current !== sessionId) return;
      setUploadedPaper(importedPaper);
      setPendingActionPrompt(null);
      setModelComparisonResult(null);
      setSingleSummaryResult(null);
      setSummaryError("");
      setSingleSummaryError("");
      setChatMessages([]);
      setChatError("");
      setActiveToolMode(mode);

      setTimeout(() => {
        workspaceRef.current?.scrollIntoView({ behavior: "smooth" });
      }, 120);

      if (mode === "compare") {
        await runComparisonOnFilename(importedPaper.saved_filename, sessionId);
      } else if (mode === "single") {
        await runSingleSummaryOnFilename(importedPaper.saved_filename, singleModel, sessionId);
      } else {
        showToast("Paper ready for Q&A chat!");
      }
    } catch (err) {
      if (paperSessionRef.current === sessionId) {
        setUploadError(err.message || "Failed to process arXiv paper.");
      }
    } finally {
      if (paperSessionRef.current === sessionId) {
        setUploadLoading(false);
      }
    }
  };

  // 3. Load Sample Demo Paper (strictly on explicit user click)
  const handleLoadDemoPaper = async () => {
    try {
      const data = await loadDemoPaperExplicit();
      if (!data) return null;
      setModelComparisonResult(null);
      setSingleSummaryResult(null);
      setSummaryError("");
      setSingleSummaryError("");
      setChatMessages([]);
      setChatError("");
      showToast("Demo paper loaded (scientific_embeddings.pdf)");
      setTimeout(() => {
        workspaceRef.current?.scrollIntoView({ behavior: "smooth" });
      }, 150);
      return data;
    } catch {
      // handled in loadDemoPaperExplicit
    }
  };

  const processSelectedFile = async (file) => {
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Invalid file type. Please select a PDF file (.pdf).");
      setUploadedPaper(null);
      return;
    }

    if (file.size === 0) {
      setUploadError("Selected PDF file is empty (0 bytes).");
      setUploadedPaper(null);
      return;
    }

    if (file.size > 25 * 1024 * 1024) {
      setUploadError("PDF exceeds the 25MB maximum upload limit.");
      setUploadedPaper(null);
      return;
    }

    const sessionId = ++paperSessionRef.current;
    setUploadLoading(true);
    setUploadStageText(`Uploading & extracting "${file.name.slice(0, 38)}"...`);
    setUploadError("");
    setUploadedPaper(null);
    setModelComparisonResult(null);
    setSingleSummaryResult(null);
    setSummaryError("");
    setSingleSummaryError("");
    setChatMessages([]);
    setChatError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetchWithTimeout(`${API_BASE}/upload-pdf`, {
        method: "POST",
        body: formData,
      }, 65000);

      if (!response.ok) {
        throw new Error(await extractApiError(response, "Failed to upload and validate PDF."));
      }

      const result = await response.json();
      if (paperSessionRef.current !== sessionId) return;
      setUploadedPaper(result);
      setPendingActionPrompt(null);
      showToast(`Uploaded: ${result.filename}`);
      setTimeout(() => {
        workspaceRef.current?.scrollIntoView({ behavior: "smooth" });
      }, 150);
    } catch (err) {
      if (paperSessionRef.current === sessionId) {
        setUploadError(err.message || "Failed to connect to backend server.");
      }
    } finally {
      if (paperSessionRef.current === sessionId) {
        setUploadLoading(false);
      }
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) processSelectedFile(file);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      processSelectedFile(files[0]);
    }
  };

  // Internal executor for comparison
  const runComparisonOnFilename = async (filename, sessionId = paperSessionRef.current) => {
    setModelSummarizing(true);
    setSummaryError("");
    try {
      const response = await fetchWithTimeout(
        `${API_BASE}/papers/${encodeURIComponent(filename)}/compare?max_length=160&min_length=40`,
        { method: "POST" },
        120000
      );

      if (!response.ok) {
        throw new Error(await extractApiError(response, "Model comparison failed."));
      }

      const data = await response.json();
      if (paperSessionRef.current !== sessionId) return;
      setModelComparisonResult(data);
      showToast("Comparison complete! FLAN-T5, BART, and LongT5 evaluated.");
    } catch (err) {
      if (paperSessionRef.current === sessionId) {
        setSummaryError(err.message || "Failed to run transformer inference.");
      }
    } finally {
      if (paperSessionRef.current === sessionId) {
        setModelSummarizing(false);
      }
    }
  };

  // Internal executor for single summary
  const runSingleSummaryOnFilename = async (filename, modelType, sessionId = paperSessionRef.current) => {
    setSingleSummarizing(true);
    setSingleSummaryError("");
    try {
      const response = await fetchWithTimeout(
        `${API_BASE}/papers/${encodeURIComponent(filename)}/summarize?model_type=${encodeURIComponent(modelType)}&max_length=160&min_length=40`,
        { method: "POST" },
        90000
      );

      if (!response.ok) {
        throw new Error(await extractApiError(response, "Summarization failed."));
      }

      const data = await response.json();
      if (paperSessionRef.current !== sessionId) return;
      setSingleSummaryResult(data);
      const modelDisplayName = modelType === "flan-t5" ? "FLAN-T5" : modelType === "long-t5" ? "LongT5" : "BART";
      showToast(`${modelDisplayName} summary generated!`);
    } catch (err) {
      if (paperSessionRef.current === sessionId) {
        setSingleSummaryError(err.message || "Failed to generate summary.");
      }
    } finally {
      if (paperSessionRef.current === sessionId) {
        setSingleSummarizing(false);
      }
    }
  };

  // 4. Compare Models Trigger from Button
  const handleRunModelComparison = async () => {
    setActiveToolMode("compare");
    setSummaryError("");

    const paper = requirePaperOrPrompt("compare", "Model Comparison (FLAN-T5 vs BART vs LongT5)");
    if (!paper) return;

    setTimeout(() => {
      workspaceRef.current?.scrollIntoView({ behavior: "smooth" });
    }, 100);

    await runComparisonOnFilename(paper.saved_filename);
  };

  // 5. Single Model Summarizer Trigger from Button
  const handleRunSingleSummarize = async (overrideModel = null) => {
    const targetModel = overrideModel || singleModel;
    setActiveToolMode("single");
    if (overrideModel) setSingleModel(overrideModel);
    setSingleSummaryError("");

    const paper = requirePaperOrPrompt("single", "Smart Summarization");
    if (!paper) return;

    setTimeout(() => {
      workspaceRef.current?.scrollIntoView({ behavior: "smooth" });
    }, 100);

    await runSingleSummaryOnFilename(paper.saved_filename, targetModel);
  };

  // 6. Interactive Chatbot Trigger
  const handleOpenChatbot = () => {
    setActiveToolMode("chat");
    setChatError("");

    const paper = requirePaperOrPrompt("chat", "Research Chatbot (Meta BART Q&A)");
    if (!paper) return;

    setTimeout(() => {
      workspaceRef.current?.scrollIntoView({ behavior: "smooth" });
    }, 100);
  };

  // 7. Send Question to PDF Chatbot
  const handleSendChatMessage = async (presetQuestion = null) => {
    const query = (presetQuestion || chatInput).trim();
    if (!query) return;

    const paper = requirePaperOrPrompt("chat", "Research Chatbot (Meta BART Q&A)");
    if (!paper) {
      setChatError("Please upload a PDF, select an arXiv paper, or load the demo paper first.");
      return;
    }

    const sessionId = paperSessionRef.current;
    const userMsg = {
      id: messageIdRef.current++,
      role: "user",
      text: query,
    };

    setChatMessages((prev) => [...prev, userMsg]);
    if (!presetQuestion) setChatInput("");
    setChatLoading(true);
    setChatError("");

    try {
      const response = await fetchWithTimeout(
        `${API_BASE}/papers/${encodeURIComponent(paper.saved_filename)}/chat`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: query, top_k: 3 }),
        },
        90000
      );

      if (!response.ok) {
        throw new Error(await extractApiError(response, "Failed to generate answer."));
      }

      const data = await response.json();
      if (paperSessionRef.current !== sessionId) return;
      const assistantMsg = {
        id: messageIdRef.current++,
        role: "assistant",
        text: data.answer || "No direct answer was generated from the paper context.",
        referenced_chunks: data.referenced_chunks || [],
        latency_seconds: data.latency_seconds,
        model: data.model,
        execution_mode: data.execution_mode,
        mode_note: data.mode_note,
      };

      setChatMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      if (paperSessionRef.current !== sessionId) return;
      // Roll back the unsent user message and preserve manual input on failure so user can retry cleanly
      setChatMessages((prev) => prev.filter((m) => m.id !== userMsg.id));
      if (!presetQuestion) setChatInput(query);
      setChatError(err.message || "Failed to answer question.");
    } finally {
      if (paperSessionRef.current === sessionId) {
        setChatLoading(false);
      }
    }
  };

  const handleChatSubmit = (e) => {
    e.preventDefault();
    handleSendChatMessage();
  };

  return (
    <div className="app">
      {/* Toast Notification */}
      {toastMessage && (
        <div className="toast-notification">
          <span>{toastMessage}</span>
        </div>
      )}

      {/* Navbar */}
      <nav className="navbar">
        <div className="logo" onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })} style={{ cursor: "pointer" }}>
          <img src="/logo.png" alt="ResearchS Logo" className="brand-logo-img" />
          <span>Research<span className="brand-accent-text">S</span></span>
        </div>

        <div className="nav-links">
          <a href="#home">Home</a>
          <button
            className="nav-text-btn"
            onClick={handleRunModelComparison}
            title="Compare FLAN-T5, BART, and LongT5 side-by-side"
          >
            <Zap size={14} className="nav-icon" /> Compare Models
          </button>
          <button
            className="nav-text-btn"
            onClick={() => handleRunSingleSummarize("bart")}
            title="Generate single abstractive summary"
          >
            <FileText size={14} className="nav-icon" /> Summarizer
          </button>
          <button
            className="nav-text-btn"
            onClick={handleOpenChatbot}
            title="Chat interactively with research paper"
          >
            <MessageSquare size={14} className="nav-icon" /> Research Chatbot
          </button>
          <a
            href="#search-box-input"
            onClick={(e) => {
              e.preventDefault();
              searchInputRef.current?.focus();
              searchInputRef.current?.scrollIntoView({ behavior: "smooth" });
            }}
          >
            <Search size={14} className="nav-icon" /> arXiv Search
          </a>
        </div>

        <button
          className={`status-button ${isBackendOnline ? "online" : "connecting"}`}
          id="system-status-badge"
          aria-label="System status"
          onClick={async () => {
            const ok = await pingBackendHealth();
            showToast(ok ? "✓ Backend API healthy" : "Waking backend server...");
          }}
          title="Click to verify backend connection"
        >
          <span className={`status-dot ${isBackendOnline ? "online" : "connecting"}`}></span>
          {backendStatus}
        </button>
      </nav>

      {/* Main Section */}
      <main id="home">
        <section
          className={`hero drag-drop-zone ${isDragging ? "dragging" : ""}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <div className="hero-badge">
            <Sparkles size={13} className="hero-badge-icon" />
            AI-Powered Research Assistant (Hugging Face Transformers)
          </div>

          <h1>
            Understand Research Papers
            <span> Faster with AI.</span>
          </h1>

          <p className="hero-description">
            Search peer-reviewed papers on arXiv, upload academic PDFs, generate
            intelligent summaries, and benchmark pretrained transformer models side-by-side.
          </p>

          {/* Search Box */}
          <div className="search-container">
            <div className="search-box">
              <span className="search-icon" aria-hidden="true">
                <Search size={18} />
              </span>

              <input
                ref={searchInputRef}
                id="search-box-input"
                type="text"
                maxLength={200}
                placeholder="Search arXiv papers (e.g. 'Attention Is All You Need', 'BERT')..."
                value={searchQuery}
                onChange={(event) => setSearchQuery(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    handleSearch();
                  }
                }}
              />

              <button onClick={handleSearch} disabled={arxivLoading}>
                {arxivLoading ? "Searching..." : "Search arXiv"}
              </button>
            </div>
          </div>

          {/* Drag Overlay Hint */}
          {isDragging && (
            <div className="drag-active-overlay">
              <UploadCloud size={36} className="text-indigo-400" />
              <p>Drop your academic research PDF here to upload</p>
            </div>
          )}

          {/* arXiv Search Results */}
          {arxivLoading && (
            <div className="upload-loading-banner" style={{ marginTop: "16px" }}>
              <span className="spinner"></span>
              Querying arXiv API for peer-reviewed papers...
            </div>
          )}

          {arxivError && (
            <div className="upload-error-banner" style={{ marginTop: "16px" }}>
              <AlertTriangle size={15} />
              <span>{arxivError}</span>
              <button onClick={() => setArxivError("")}><X size={14} /></button>
            </div>
          )}

          {arxivResults.length > 0 && (
            <div className="arxiv-results-panel">
              <div className="arxiv-results-header">
                <h3>Papers found for "{lastSearchedQuery || searchQuery}" ({arxivResults.length})</h3>
                <button onClick={() => { setArxivResults([]); setArxivFallbackUsed(false); }}><X size={14} /> Close</button>
              </div>
              {arxivFallbackUsed && (
                <div className="upload-error-banner" style={{ marginTop: "8px", marginBottom: "12px", background: "rgba(251, 191, 36, 0.1)", borderColor: "rgba(251, 191, 36, 0.35)", color: "#fde68a" }}>
                  <AlertTriangle size={14} />
                  <span>Live arXiv API was unreachable or timed out — showing curated benchmark papers instead.</span>
                </div>
              )}
              <div className="arxiv-cards-grid">
                {arxivResults.map((paper, idx) => (
                  <div key={paper.arxiv_id || idx} className="arxiv-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                      <span className="arxiv-date">
                        <Calendar size={11} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                        {paper.published}
                      </span>
                      {paper.arxiv_url && paper.arxiv_url.startsWith("https://arxiv.org/") && (
                        <a
                          href={paper.arxiv_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          style={{ fontSize: "11px", color: "#93c5fd", textDecoration: "underline" }}
                          title="Open original paper on arXiv.org"
                        >
                          arXiv ↗
                        </a>
                      )}
                    </div>
                    <h4>{paper.title || "Untitled"}</h4>
                    <p className="arxiv-authors">By {(paper.authors && paper.authors.length > 0) ? paper.authors.join(", ") : "Unknown Authors"}</p>
                    <p className="arxiv-abstract">{(paper.summary || "No abstract available.").slice(0, 180)}...</p>
                    
                    {/* Direct Actions on the exact arXiv paper */}
                    <div className="arxiv-card-actions">
                      <button
                        className="arxiv-load-btn"
                        onClick={() => handleSelectArxivPaper(paper, "compare")}
                        disabled={uploadLoading || modelSummarizing || singleSummarizing || chatLoading}
                        title="Analyze and compare FLAN-T5, BART, and LongT5 on this specific arXiv paper"
                      >
                        <Zap size={13} /> Compare Models
                      </button>
                      <button
                        className="arxiv-summary-btn"
                        onClick={() => handleSelectArxivPaper(paper, "single")}
                        disabled={uploadLoading || modelSummarizing || singleSummarizing || chatLoading}
                        title="Generate summary of this specific arXiv paper"
                      >
                        <FileText size={13} /> Summarize
                      </button>
                      <button
                        className="arxiv-chat-btn"
                        onClick={() => handleSelectArxivPaper(paper, "chat")}
                        disabled={uploadLoading || modelSummarizing || singleSummarizing || chatLoading}
                        title="Chat interactively with this specific arXiv paper"
                      >
                        <MessageSquare size={13} /> Chat
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 5 Interactive Action Buttons */}
          <div className="hero-actions">
            <button
              className="primary-button cta-glow"
              onClick={handleRunModelComparison}
              disabled={modelSummarizing || uploadLoading}
              title="Executes FLAN-T5 vs BART vs LongT5 comparison side-by-side"
            >
              <Zap size={15} />
              {modelSummarizing ? "Running Transformers..." : "Compare Models (FLAN-T5 vs BART vs LongT5)"}
            </button>

            <button
              className="secondary-button"
              onClick={() => handleRunSingleSummarize("bart")}
              disabled={singleSummarizing || uploadLoading}
              title="Generates abstractive summary using FLAN-T5, BART, or LongT5"
            >
              <FileText size={15} />
              {singleSummarizing ? "Summarizing..." : "Smart Summary"}
            </button>

            <button
              className="secondary-button"
              onClick={handleOpenChatbot}
              disabled={uploadLoading}
              title="Ask questions and get grounded answers using Meta BART"
            >
              <MessageSquare size={15} />
              Ask Paper (Q&A)
            </button>

            <button
              className="secondary-button upload-trigger-btn"
              onClick={handleUploadClick}
              disabled={uploadLoading || modelSummarizing || singleSummarizing || chatLoading}
              title="Upload your own research paper (.pdf)"
            >
              <UploadCloud size={15} />
              {uploadLoading ? "Processing..." : "Upload Custom PDF"}
            </button>

            <button
              className="demo-paper-button"
              onClick={handleLoadDemoPaper}
              disabled={uploadLoading || modelSummarizing || singleSummarizing || chatLoading}
              title="Loads the sample NLP research paper for testing"
            >
              <Sparkles size={15} />
              Demo Paper
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf"
              onChange={handleFileChange}
              className="hidden-input"
            />
          </div>

          {/* Upload Status Feedback */}
          {uploadLoading && (
            <div className="upload-loading-banner">
              <span className="spinner"></span>
              {uploadStageText}
            </div>
          )}

          {uploadError && (
            <div className="upload-error-banner">
              <AlertTriangle size={15} />
              <span>{uploadError}</span>
              <button onClick={() => setUploadError("")}><X size={14} /></button>
            </div>
          )}

          {/* Explicit Paper Required Prompt (when user triggers a service without any paper loaded) */}
          {!uploadedPaper && pendingActionPrompt && !uploadLoading && (
            <div className="no-paper-prompt-card" ref={promptCardRef}>
              <div className="no-paper-prompt-header">
                <div className="no-paper-prompt-title">
                  <FileText size={18} className="text-indigo-400" />
                  <div>
                    <h4>No Research Paper Loaded</h4>
                    <p>
                      Choose a paper before running <strong>{pendingActionPrompt.label}</strong>:
                    </p>
                  </div>
                </div>
                <button
                  className="clear-paper-button"
                  onClick={() => setPendingActionPrompt(null)}
                  title="Dismiss"
                >
                  <X size={15} />
                </button>
              </div>
              <div className="no-paper-prompt-actions">
                <button className="primary-button" onClick={handleUploadClick}>
                  <UploadCloud size={15} /> Upload Custom PDF
                </button>
                <button
                  className="secondary-button"
                  onClick={() => {
                    searchInputRef.current?.focus();
                    searchInputRef.current?.scrollIntoView({ behavior: "smooth" });
                  }}
                >
                  <Search size={15} /> Search arXiv
                </button>
                <button className="demo-paper-button" onClick={handleLoadDemoPaper}>
                  <Sparkles size={15} /> Load Demo Paper
                </button>
              </div>
            </div>
          )}

          {/* Active Uploaded Paper Workspace */}
          {uploadedPaper && (
            <div className="uploaded-container" ref={workspaceRef}>
              <div className="uploaded-card">
                <div className="uploaded-card-icon">
                  <FileText size={22} className="text-indigo-400" />
                </div>
                <div className="uploaded-card-info">
                  <h4>{uploadedPaper.filename}</h4>
                  <p>
                    Size: <strong>{uploadedPaper.file_size_kb} KB</strong>
                    {uploadedPaper.preprocessing?.page_count ? (
                      <>
                        {" "}• Pages: <strong>
                          {uploadedPaper.preprocessing.truncated
                            ? `${uploadedPaper.preprocessing.page_count} (first ${uploadedPaper.preprocessing.pages_processed || 150} processed)`
                            : uploadedPaper.preprocessing.page_count}
                        </strong>
                      </>
                    ) : null}
                    {" "}• Status:{" "}
                    <span className="success-tag">
                      <Check size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "3px" }} />
                      Extracted & Preprocessed ({uploadedPaper.preprocessing?.extractor || "PDF Parser"})
                    </span>
                  </p>
                </div>
                <button
                  className="clear-paper-button"
                  onClick={() => {
                    paperSessionRef.current += 1;
                    setUploadedPaper(null);
                    setShowPreprocessedDetails(false);
                    setModelComparisonResult(null);
                    setSingleSummaryResult(null);
                    setSummaryError("");
                    setSingleSummaryError("");
                    setModelSummarizing(false);
                    setSingleSummarizing(false);
                    setChatLoading(false);
                    setChatMessages([]);
                    setChatError("");
                  }}
                  title="Remove paper"
                >
                  <X size={15} />
                </button>
              </div>

              {/* Preprocessing Metrics & Inspection */}
              {uploadedPaper.preprocessing && (
                <div className="preprocessing-details">
                  <div className="metrics-grid">
                    <div className="metric-box">
                      <span className="metric-label">
                        <Cpu size={13} style={{ display: "inline", verticalAlign: "middle", marginRight: "5px" }} />
                        Extraction Engine
                      </span>
                      <span className="metric-value">{uploadedPaper.preprocessing.extractor}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">
                        <FileText size={13} style={{ display: "inline", verticalAlign: "middle", marginRight: "5px" }} />
                        Cleaned Words
                      </span>
                      <span className="metric-value">
                        {uploadedPaper.preprocessing.cleaned_metrics?.word_count?.toLocaleString() || "—"}
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">
                        <Layers size={13} style={{ display: "inline", verticalAlign: "middle", marginRight: "5px" }} />
                        Noise Cleaned
                      </span>
                      <span className="metric-value highlight-green">
                        {uploadedPaper.preprocessing.cleaned_metrics?.noise_reduction_pct || 0}%
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">
                        <SlidersHorizontal size={13} style={{ display: "inline", verticalAlign: "middle", marginRight: "5px" }} />
                        Chunks Created
                      </span>
                      <span className="metric-value highlight-purple">
                        {uploadedPaper.preprocessing.chunking?.total_chunks || 0}
                      </span>
                    </div>
                  </div>

                  <div className="preprocessing-actions">
                    <button
                      className="preview-toggle-btn"
                      onClick={() => setShowPreprocessedDetails(!showPreprocessedDetails)}
                    >
                      {showPreprocessedDetails ? (
                        <><ChevronUp size={14} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} /> Hide Preprocessed Chunks</>
                      ) : (
                        <><ChevronDown size={14} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} /> Inspect Cleaned Text & Chunks</>
                      )}
                    </button>
                  </div>

                  {showPreprocessedDetails && (
                    <div className="preprocessed-inspector">
                      <div className="inspector-section">
                        <h5>Cleaned Research Text Preview</h5>
                        <pre className="text-preview-box">
                          {uploadedPaper.preprocessing.preview_text}
                        </pre>
                      </div>

                      {uploadedPaper.preprocessing.chunks?.length > 0 && (
                        <div className="inspector-section">
                          <h5>Sentence-Aware Chunks for Transformers ({uploadedPaper.preprocessing.chunks.length})</h5>
                          <div className="chunks-list">
                            {uploadedPaper.preprocessing.chunks.slice(0, 4).map((chunk) => (
                              <div key={chunk.chunk_index} className="chunk-item">
                                <div className="chunk-header">
                                  <span>Chunk #{chunk.chunk_index + 1}</span>
                                  <span>{chunk.word_count} words • ~{chunk.estimated_tokens} tokens</span>
                                </div>
                                <p className="chunk-body">{chunk.text}</p>
                              </div>
                            ))}
                            {uploadedPaper.preprocessing.chunks.length > 4 && (
                              <p className="more-chunks-note">
                                + {uploadedPaper.preprocessing.chunks.length - 4} more chunks ready for FLAN-T5 & BART
                              </p>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Tool Selection Tabs */}
                  <div className="tool-tabs-container">
                    <button
                      className={`tool-tab-btn ${activeToolMode === "compare" ? "active" : ""}`}
                      onClick={() => setActiveToolMode("compare")}
                    >
                      <Zap size={14} /> Compare Models (FLAN-T5 vs BART vs LongT5)
                    </button>
                    <button
                      className={`tool-tab-btn ${activeToolMode === "single" ? "active" : ""}`}
                      onClick={() => setActiveToolMode("single")}
                    >
                      <FileText size={14} /> Single Model Summarizer
                    </button>
                    <button
                      className={`tool-tab-btn ${activeToolMode === "chat" ? "active" : ""}`}
                      onClick={() => setActiveToolMode("chat")}
                    >
                      <MessageSquare size={14} /> Chat with Paper (Q&A)
                    </button>
                  </div>

                  {/* MODE 1: MODEL COMPARISON */}
                  {activeToolMode === "compare" && (
                    <div className="mode-content-box">
                      <div className="model-comparison-trigger">
                        <button
                          className="compare-models-cta"
                          onClick={handleRunModelComparison}
                          disabled={modelSummarizing}
                        >
                          <Zap size={16} />
                          {modelSummarizing
                            ? "Benchmarking 3 Transformer Models..."
                            : "Run 3-Model Comparison (FLAN-T5 vs. BART vs. LongT5)"}
                        </button>
                      </div>

                      {modelSummarizing && (
                        <div className="models-running-banner">
                          <div className="spinner"></div>
                          <span>
                            Executing sequential transformer inference across Google FLAN-T5, Meta BART, and Google LongT5...
                          </span>
                        </div>
                      )}

                      {summaryError && (
                        <div className="upload-error-banner" style={{ marginTop: "12px" }}>
                          <AlertTriangle size={15} />
                          <span>{summaryError}</span>
                          <button onClick={() => setSummaryError("")}><X size={14} /></button>
                        </div>
                      )}

                      {/* Comparison Results */}
                      {modelComparisonResult && (
                        <div className="comparison-results-panel">
                          {/* Winner / Criterion 14 Banner */}
                          <div className="winner-banner">
                            <div className="winner-title">
                              <span className="winner-trophy"><Trophy size={32} className="trophy-gold" /></span>
                              <div>
                                <span className="winner-label">EVALUATED BEST MODEL (CRITERION 14)</span>
                                <h4>{modelComparisonResult.comparison.best_overall_model}</h4>
                              </div>
                            </div>
                            <p className="winner-reason">{modelComparisonResult.comparison.selection_reason}</p>
                            <div className="pkl-tag">
                              <span><Database size={13} style={{ display: "inline", verticalAlign: "middle", marginRight: "5px" }} /> Serialized Artifact Checkpoint:</span>
                              <code>{modelComparisonResult.comparison.best_model_pkl_saved}</code>
                              <span className="success-tag">
                                <Check size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "3px" }} />
                                Exported best_model.pkl
                              </span>
                            </div>
                          </div>

                          {/* 3-Model Side by Side Grid */}
                          <div className="comparison-grid">
                            {/* Card 1: FLAN-T5 */}
                            {modelComparisonResult.models.flan_t5 && (
                              <div className={`model-result-card flan-card ${modelComparisonResult.comparison.best_overall_model?.includes("FLAN-T5") ? "best-model-card" : ""}`}>
                                <div className="model-card-header">
                                  <h4 className="model-card-title">Google FLAN-T5</h4>
                                  <span className="speed-badge">
                                    <Clock size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                                    {modelComparisonResult.models.flan_t5.latency_seconds}s
                                  </span>
                                </div>

                                <div className="model-card-body">
                                  <p className="model-summary-text">{modelComparisonResult.models.flan_t5.summary}</p>
                                  <button
                                    className={`copy-summary-btn ${copiedId === "comp-flan" ? "copied" : ""}`}
                                    onClick={() => handleCopyText(modelComparisonResult.models.flan_t5.summary, "Google FLAN-T5 summary", "comp-flan")}
                                    title="Copy summary text"
                                  >
                                    {copiedId === "comp-flan" ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
                                  </button>
                                </div>

                                <div className="model-card-metrics">
                                  <div className="metric-chip" title="ROUGE-1 F1: Unigram lexical overlap against source text">
                                    <span className="chip-label">ROUGE-1</span>
                                    <span className="chip-val">{modelComparisonResult.models.flan_t5.evaluation?.rouge_scores?.rouge1?.f1 ?? "—"}</span>
                                  </div>
                                  <div className="metric-chip" title="ROUGE-2 F1: Bigram overlap">
                                    <span className="chip-label">ROUGE-2</span>
                                    <span className="chip-val">{modelComparisonResult.models.flan_t5.evaluation?.rouge_scores?.rouge2?.f1 ?? "—"}</span>
                                  </div>
                                  <div className="metric-chip" title="Summary word count">
                                    <span className="chip-label">WORDS</span>
                                    <span className="chip-val">{modelComparisonResult.models.flan_t5.word_count}</span>
                                  </div>
                                </div>
                              </div>
                            )}

                            {/* Card 2: BART */}
                            {modelComparisonResult.models.bart && (
                              <div className={`model-result-card bart-card ${modelComparisonResult.comparison.best_overall_model?.includes("BART") ? "best-model-card" : ""}`}>
                                <div className="model-card-header">
                                  <h4 className="model-card-title">Meta BART</h4>
                                  <span className="speed-badge">
                                    <Clock size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                                    {modelComparisonResult.models.bart.latency_seconds}s
                                  </span>
                                </div>

                                <div className="model-card-body">
                                  <p className="model-summary-text">{modelComparisonResult.models.bart.summary}</p>
                                  <button
                                    className={`copy-summary-btn ${copiedId === "comp-bart" ? "copied" : ""}`}
                                    onClick={() => handleCopyText(modelComparisonResult.models.bart.summary, "Meta BART summary", "comp-bart")}
                                    title="Copy summary text"
                                  >
                                    {copiedId === "comp-bart" ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
                                  </button>
                                </div>

                                <div className="model-card-metrics">
                                  <div className="metric-chip" title="ROUGE-1 F1: Unigram lexical overlap against source text">
                                    <span className="chip-label">ROUGE-1</span>
                                    <span className="chip-val highlight-green">{modelComparisonResult.models.bart.evaluation?.rouge_scores?.rouge1?.f1 ?? "—"}</span>
                                  </div>
                                  <div className="metric-chip" title="ROUGE-2 F1: Bigram overlap">
                                    <span className="chip-label">ROUGE-2</span>
                                    <span className="chip-val highlight-green">{modelComparisonResult.models.bart.evaluation?.rouge_scores?.rouge2?.f1 ?? "—"}</span>
                                  </div>
                                  <div className="metric-chip" title="Summary word count">
                                    <span className="chip-label">WORDS</span>
                                    <span className="chip-val highlight-green">{modelComparisonResult.models.bart.word_count}</span>
                                  </div>
                                </div>
                              </div>
                            )}

                            {/* Card 3: LongT5 */}
                            {modelComparisonResult.models.long_t5 && (
                              <div className={`model-result-card longt5-card ${modelComparisonResult.comparison.best_overall_model?.includes("LongT5") ? "best-model-card" : ""}`}>
                                <div className="model-card-header">
                                  <h4 className="model-card-title">Google LongT5</h4>
                                  <span className="speed-badge">
                                    <Clock size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                                    {modelComparisonResult.models.long_t5.latency_seconds}s
                                  </span>
                                </div>

                                <div className="model-card-body">
                                  <p className="model-summary-text">{modelComparisonResult.models.long_t5.summary}</p>
                                  <button
                                    className={`copy-summary-btn ${copiedId === "comp-longt5" ? "copied" : ""}`}
                                    onClick={() => handleCopyText(modelComparisonResult.models.long_t5.summary, "Google LongT5 summary", "comp-longt5")}
                                    title="Copy summary text"
                                  >
                                    {copiedId === "comp-longt5" ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
                                  </button>
                                </div>

                                <div className="model-card-metrics">
                                  <div className="metric-chip" title="ROUGE-1 F1: Unigram lexical overlap against source text">
                                    <span className="chip-label">ROUGE-1</span>
                                    <span className="chip-val highlight-blue">{modelComparisonResult.models.long_t5.evaluation?.rouge_scores?.rouge1?.f1 ?? "—"}</span>
                                  </div>
                                  <div className="metric-chip" title="ROUGE-2 F1: Bigram overlap">
                                    <span className="chip-label">ROUGE-2</span>
                                    <span className="chip-val highlight-blue">{modelComparisonResult.models.long_t5.evaluation?.rouge_scores?.rouge2?.f1 ?? "—"}</span>
                                  </div>
                                  <div className="metric-chip" title="Summary word count">
                                    <span className="chip-label">WORDS</span>
                                    <span className="chip-val highlight-blue">{modelComparisonResult.models.long_t5.word_count}</span>
                                  </div>
                                </div>
                              </div>
                            )}
                          </div>

                          {/* Agreement & Meta Footer */}
                          <div className="comparison-footer">
                            <span>Agreement FLAN-T5 ↔ BART: <strong>{modelComparisonResult.comparison.cross_model_agreement_rouge1_f1 ?? "—"}</strong></span>
                            <span>Agreement BART ↔ LongT5: <strong>{modelComparisonResult.comparison.cross_model_agreement_bart_longt5_rouge1_f1 ?? "—"}</strong></span>
                            <span>Source Words Analyzed: <strong>{modelComparisonResult.source_word_count}</strong></span>
                            <span>ROUGE Basis: <strong>Source-text coverage</strong></span>
                            {modelComparisonResult.execution_mode === "semantic_fallback" && (
                              <span style={{ color: "#fde68a" }}>Mode: <strong>Fast Semantic Fallback (constrained RAM)</strong></span>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {/* MODE 2: SINGLE MODEL SUMMARIZER */}
                  {activeToolMode === "single" && (
                    <div className="mode-content-box single-model-box">
                      <div className="single-model-controls">
                        <div className="control-group" style={{ width: "100%" }}>
                          <label style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                            <SlidersHorizontal size={14} className="text-indigo-400" />
                            Select Pretrained Transformer Architecture:
                          </label>

                          {/* Interactive Segmented Model Cards */}
                          <div className="model-cards-selector">
                            <div
                              className={`model-option-card ${singleModel === "flan-t5" ? "selected" : ""}`}
                              onClick={() => setSingleModel("flan-t5")}
                            >
                              <div className="model-option-header">
                                <span className="model-option-title"><Zap size={14} className="text-indigo-400" /> Google FLAN-T5</span>
                                <span className="model-param-badge">250M params</span>
                              </div>
                              <p className="model-option-desc">Instruction Seq2Seq • Concise, factual extraction</p>
                            </div>

                            <div
                              className={`model-option-card ${singleModel === "bart" ? "selected" : ""}`}
                              onClick={() => setSingleModel("bart")}
                            >
                              <div className="model-option-header">
                                <span className="model-option-title"><FileText size={14} className="text-emerald-400" /> Meta BART</span>
                                <span className="model-param-badge">406M params</span>
                              </div>
                              <p className="model-option-desc">Denoising Autoencoder • Rich abstractive narrative</p>
                            </div>

                            <div
                              className={`model-option-card ${singleModel === "long-t5" ? "selected" : ""}`}
                              onClick={() => setSingleModel("long-t5")}
                            >
                              <div className="model-option-header">
                                <span className="model-option-title"><Sparkles size={14} className="text-sky-400" /> Google LongT5</span>
                                <span className="model-param-badge">4096 tokens</span>
                              </div>
                              <p className="model-option-desc">TGlobal Attention • Multi-chunk extended context</p>
                            </div>
                          </div>
                        </div>

                        <button
                          className="compare-models-cta"
                          onClick={() => handleRunSingleSummarize()}
                          disabled={singleSummarizing}
                          style={{ marginTop: "12px", width: "100%" }}
                        >
                          <FileText size={15} />
                          {singleSummarizing ? "Summarizing with Transformers..." : `Generate Summary with ${singleModel === "flan-t5" ? "Google FLAN-T5" : singleModel === "bart" ? "Meta BART" : "Google LongT5"}`}
                        </button>
                      </div>

                      {singleSummarizing && (
                        <div className="models-running-banner">
                          <div className="spinner"></div>
                          <span>
                            {singleModel === "long-t5"
                              ? "Ingesting multi-chunk context and generating LongT5 summary (Transient Global Attention)..."
                              : `Generating abstractive summary using ${singleModel}...`}
                          </span>
                        </div>
                      )}

                      {singleSummaryError && (
                        <div className="upload-error-banner" style={{ marginTop: "12px" }}>
                          <AlertTriangle size={15} />
                          <span>{singleSummaryError}</span>
                          <button onClick={() => setSingleSummaryError("")}><X size={14} /></button>
                        </div>
                      )}

                      {singleSummaryResult && (
                        <div className="single-summary-card">
                          <div className="single-summary-header">
                            <div>
                              <h4>{singleSummaryResult.model} Summary</h4>
                              <span className="model-arch-badge">{singleSummaryResult.architecture || singleSummaryResult.model}</span>
                            </div>
                            <span className="speed-badge">
                              <Clock size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                              {singleSummaryResult.latency_seconds}s
                            </span>
                          </div>

                          <div className="model-summary-box" style={{ marginTop: "12px" }}>
                            <p className="single-summary-text">{singleSummaryResult.summary}</p>
                            <button
                              className={`copy-summary-btn ${copiedId === "single-summary" ? "copied" : ""}`}
                              onClick={() => handleCopyText(singleSummaryResult.summary, `${singleSummaryResult.model} summary`, "single-summary")}
                              title="Copy summary text"
                            >
                              {copiedId === "single-summary" ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
                            </button>
                          </div>

                          {singleSummaryResult.scientific_note && (
                            <div className="model-scientific-note">
                              <strong>Architecture Insight:</strong> {singleSummaryResult.scientific_note}
                            </div>
                          )}
                          {singleSummaryResult.execution_mode === "semantic_fallback" && singleSummaryResult.mode_note && (
                            <div className="model-scientific-note" style={{ borderColor: "rgba(251, 191, 36, 0.3)", color: "#fde68a" }}>
                              <strong>Execution Mode:</strong> {singleSummaryResult.mode_note}
                            </div>
                          )}

                          <div className="eval-metrics-row" style={{ marginTop: "14px" }}>
                            <div className="metric-chip" title="ROUGE-1 F1">
                              <span className="chip-label">ROUGE-1 F1</span>
                              <span className="chip-val">{singleSummaryResult.evaluation?.rouge_scores?.rouge1?.f1 ?? "—"}</span>
                            </div>
                            <div className="metric-chip" title="ROUGE-2 F1">
                              <span className="chip-label">ROUGE-2 F1</span>
                              <span className="chip-val">{singleSummaryResult.evaluation?.rouge_scores?.rouge2?.f1 ?? "—"}</span>
                            </div>
                            <div className="metric-chip" title="ROUGE-L F1">
                              <span className="chip-label">ROUGE-L F1</span>
                              <span className="chip-val">{singleSummaryResult.evaluation?.rouge_scores?.rougeL?.f1 ?? "—"}</span>
                            </div>
                            <div className="metric-chip" title="Generated summary word count">
                              <span className="chip-label">Output Words</span>
                              <span className="chip-val">{singleSummaryResult.word_count ?? "—"} words</span>
                            </div>
                            {singleSummaryResult.input_words_analyzed && (
                              <div className="metric-chip" title="Total document words ingested into model context">
                                <span className="chip-label">Context Digested</span>
                                <span className="chip-val highlight-green">{singleSummaryResult.input_words_analyzed} words</span>
                              </div>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {/* MODE 3: RESEARCH PAPER CHATBOT (Step 26) */}
                  {activeToolMode === "chat" && (
                    <div className="mode-content-box chat-mode-box">
                      <div className="chat-interface-card">
                        <div className="chat-card-header">
                          <div className="chat-header-title">
                            <span className="chat-icon"><MessageSquare size={18} className="text-indigo-400" /></span>
                            <div>
                              <h4>Research Paper Assistant (Context-Aware Q&A)</h4>
                              <span className="model-arch-badge">TF-IDF Chunk Retrieval + Meta BART (RAG)</span>
                            </div>
                          </div>
                          <div className="chat-header-actions">
                            {chatMessages.length > 0 && (
                              <button
                                className="chat-clear-btn"
                                onClick={() => setChatMessages([])}
                                title="Clear conversation"
                              >
                                <RotateCcw size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                                Clear Chat
                              </button>
                            )}
                          </div>
                        </div>

                        {/* Suggested Starter Questions */}
                        <div className="chat-starters">
                          <span className="starters-label">Suggested Starter Questions:</span>
                          <div className="starters-pills">
                            {[
                              "What is the main technique or topic proposed in this paper?",
                              "What datasets or experimental setups were evaluated?",
                              "What are the key limitations or future directions?",
                              "Summarize the core experimental findings and conclusion.",
                            ].map((starter, i) => (
                              <button
                                key={i}
                                className="starter-pill"
                                onClick={() => handleSendChatMessage(starter)}
                                disabled={chatLoading}
                              >
                                {starter}
                              </button>
                            ))}
                          </div>
                        </div>

                        {/* Message Thread */}
                        <div className="chat-messages-container">
                          {chatMessages.length === 0 ? (
                            <div className="chat-empty-state">
                              <Bot size={40} className="chat-empty-icon text-indigo-400" />
                              <h4>Ask anything about {uploadedPaper.filename}</h4>
                              <p>
                                Questions are answered with evidence directly retrieved from the paper's sentence-aware chunks using Meta BART (facebook/bart-large-cnn).
                              </p>
                            </div>
                          ) : (
                            chatMessages.map((msg) => (
                              <div key={msg.id} className={`chat-message-row ${msg.role}`}>
                                <div className="chat-avatar">
                                  {msg.role === "user" ? <User size={15} /> : <Zap size={15} />}
                                </div>
                                <div className="chat-bubble">
                                  <div className="chat-bubble-header">
                                    <span className="sender-name">
                                      {msg.role === "user" ? "You" : `ResearchS AI · ${msg.model || "Meta BART"}`}
                                    </span>
                                    {msg.latency_seconds && (
                                      <span className="chat-latency">
                                        <Clock size={11} style={{ display: "inline", verticalAlign: "middle", marginRight: "3px" }} />
                                        {msg.latency_seconds}s
                                      </span>
                                    )}
                                  </div>
                                  <div className="chat-bubble-body">
                                    <p>{msg.text}</p>
                                  </div>
                                  {msg.role === "assistant" && (
                                    <div className="chat-bubble-footer">
                                      <button
                                        className={`chat-copy-btn ${copiedId === `chat-${msg.id}` ? "copied" : ""}`}
                                        onClick={() => handleCopyText(msg.text, "Answer", `chat-${msg.id}`)}
                                      >
                                        {copiedId === `chat-${msg.id}` ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
                                      </button>

                                      {msg.referenced_chunks && msg.referenced_chunks.length > 0 && (
                                        <details className="chat-citations-details">
                                          <summary>
                                            <BookOpen size={12} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                                            Cited Chunks ({msg.referenced_chunks.length})
                                          </summary>
                                          <div className="citations-list">
                                            {msg.referenced_chunks.map((ref, idx) => (
                                              <div key={idx} className="citation-snippet">
                                                <div className="citation-header">
                                                  <span className="citation-tag">
                                                    Chunk #{ref.chunk_index + 1}
                                                    {ref.page_numbers?.length > 0 && ` • p. ${ref.page_numbers.join(", ")}`}
                                                  </span>
                                                  <span className="similarity-tag">Similarity: {ref.similarity_score}</span>
                                                </div>
                                                <p className="citation-text">"{ref.preview}"</p>
                                              </div>
                                            ))}
                                          </div>
                                        </details>
                                      )}
                                    </div>
                                  )}
                                </div>
                              </div>
                            ))
                          )}

                          {chatLoading && (
                            <div className="chat-message-row assistant">
                              <div className="chat-avatar"><Zap size={15} /></div>
                              <div className="chat-bubble loading">
                                <div className="chat-typing-indicator">
                                  <span></span>
                                  <span></span>
                                  <span></span>
                                </div>
                                <span className="typing-text">Retrieving relevant chunks & generating answer with Meta BART...</span>
                              </div>
                            </div>
                          )}

                          <div ref={chatEndRef} />
                        </div>

                        {chatError && (
                          <div className="upload-error-banner" style={{ margin: "10px 16px" }}>
                            <AlertTriangle size={15} />
                            <span>{chatError}</span>
                            <button onClick={() => setChatError("")}><X size={14} /></button>
                          </div>
                        )}

                        {/* Chat Input Bar */}
                        <form className="chat-input-bar" onSubmit={handleChatSubmit}>
                          <input
                            type="text"
                            maxLength={1000}
                            value={chatInput}
                            onChange={(e) => setChatInput(e.target.value)}
                            placeholder={`Ask a question about ${uploadedPaper.filename}...`}
                            disabled={chatLoading}
                            className="chat-text-input"
                          />
                          <button
                            type="submit"
                            className="chat-send-btn"
                            disabled={chatLoading || !chatInput.trim()}
                            title="Send question"
                          >
                            <Send size={13} style={{ display: "inline", verticalAlign: "middle", marginRight: "4px" }} />
                            {chatLoading ? "..." : "Send"}
                          </button>
                        </form>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <p className="supported-text">
            Supports research papers from <strong>arXiv</strong> and PDF uploads
          </p>
        </section>

        {/* Features (All 100% Clickable!) */}
        <section className="features" id="features">
          <div className="section-heading">
            <p>POWERED BY HUGGING FACE TRANSFORMERS</p>
            <h2>Everything you need to understand research.</h2>
          </div>

          <div className="feature-grid">
            <div
              className="feature-card clickable"
              onClick={() => {
                searchInputRef.current?.focus();
                searchInputRef.current?.scrollIntoView({ behavior: "smooth" });
              }}
              title="Click to search arXiv"
            >
              <div className="feature-icon purple"><Search size={22} /></div>
              <h3>Search Papers</h3>
              <p>
                Discover research papers directly from arXiv using topics,
                keywords, or paper titles.
              </p>
              <span className="card-click-hint">Click to search arXiv →</span>
            </div>

            <div
              className="feature-card clickable"
              onClick={() => handleRunSingleSummarize("flan-t5")}
              title="Click to generate Single Model Summary"
            >
              <div className="feature-icon blue"><FileText size={22} /></div>
              <h3>Smart Summaries</h3>
              <p>
                Generate high-quality abstractive summaries using Google FLAN-T5, Meta BART, or Google LongT5.
              </p>
              <span className="card-click-hint">Click to generate summary →</span>
            </div>

            <div
              className="feature-card clickable"
              onClick={handleRunModelComparison}
              title="Click to run 3-Model Comparison (FLAN-T5 vs BART vs LongT5)"
            >
              <div className="feature-icon green"><Zap size={22} /></div>
              <h3>Model Comparison</h3>
              <p>
                Compare FLAN-T5, BART, and LongT5 side-by-side with ROUGE-1, ROUGE-2, and latency benchmarks.
              </p>
              <span className="card-click-hint">Click to compare models →</span>
            </div>

            <div
              className="feature-card clickable"
              onClick={handleOpenChatbot}
              title="Click to open Research Chatbot"
            >
              <div className="feature-icon orange"><MessageSquare size={22} /></div>
              <h3>Research Chatbot</h3>
              <p>
                Ask questions about your uploaded research paper and receive
                context-aware answers powered by Meta BART (RAG) and grounded in paper chunks.
              </p>
              <span className="card-click-hint">Open Chatbot (Live) →</span>
            </div>
          </div>
        </section>

        {/* Workflow */}
        <section className="workflow" id="workflow">
          <div className="section-heading">
            <p>HOW IT WORKS</p>
            <h2>From research paper to understanding in minutes.</h2>
          </div>

          <div className="workflow-grid">
            <div className="workflow-step">
              <span>01</span>
              <h3>Upload PDF / arXiv</h3>
              <p>Upload any scientific PDF paper or search directly on arXiv.</p>
            </div>

            <div className="workflow-step">
              <span>02</span>
              <h3>Clean & Preprocess</h3>
              <p>PyMuPDF extracts text, cleans citation noise, and chunks by sentences.</p>
            </div>

            <div className="workflow-step">
              <span>03</span>
              <h3>Transformer Inference</h3>
              <p>Hugging Face FLAN-T5, BART, and LongT5 run beam-search inference on GPU.</p>
            </div>

            <div className="workflow-step">
              <span>04</span>
              <h3>Evaluate & Checkpoint</h3>
              <p>ROUGE metrics determine the winner and serialize to best_model.pkl.</p>
            </div>
          </div>
        </section>

        {/* Footer */}
        <footer className="app-footer" role="contentinfo" style={{ textAlign: "center", padding: "48px 24px 32px", borderTop: "1px solid rgba(255,255,255,0.08)", marginTop: "64px", color: "#94a3b8", fontSize: "0.875rem" }}>
          <p>© {new Date().getFullYear()} ResearchS — AI-Powered Academic Research Assistant. Built with React 19, FastAPI, and Hugging Face Transformers. Open Source under MIT License.</p>
          <p style={{ marginTop: "8px", fontSize: "0.8rem", opacity: 0.8 }}>Deployed on Render Cloud • Evaluated on ROUGE-1/2/L Benchmarks</p>
        </footer>
      </main>
    </div>
  );
}

export default App;