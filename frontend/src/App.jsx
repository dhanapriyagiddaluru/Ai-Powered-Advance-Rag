import { useState, useRef, useEffect } from 'react';
import './index.css';

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [openSourcesId, setOpenSourcesId] = useState(null);
  
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const toggleSources = (id) => {
    setOpenSourcesId(openSourcesId === id ? null : id);
  };

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMessage = { id: Date.now(), role: 'user', content: input };
    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      // Connect to the local FastAPI backend
      const response = await fetch('http://127.0.0.1:8000/query', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question: userMessage.content }),
      });

      if (!response.ok) {
        throw new Error('Network response was not ok');
      }

      const data = await response.json();
      
      const assistantMessage = {
        id: Date.now() + 1,
        role: 'assistant',
        content: data.answer,
        sources: data.sources,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      console.error('Error fetching data:', error);
      const errorMessage = {
        id: Date.now() + 1,
        role: 'assistant',
        content: 'Sorry, I encountered an error. Please ensure the backend is running.',
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <>
      {/* Background Animated Blobs */}
      <div className="blob-container">
        <div className="blob blob-1"></div>
        <div className="blob blob-2"></div>
      </div>

      <div className="app-container">
        <div className="header">
          <h1>React RAG Co-Pilot</h1>
          <p>AI-Powered Smart Recruitment Assistant</p>
        </div>

        <div className="chat-container">
          {messages.length === 0 && (
            <div style={{ textAlign: 'center', color: 'var(--text-muted)', marginTop: '40px' }}>
              <h2 style={{ marginBottom: '10px' }}>Welcome!</h2>
              <p>Ask a question about the candidate or job description.</p>
            </div>
          )}

          {messages.map((msg) => (
            <div key={msg.id} style={{ display: 'flex', flexDirection: 'column' }}>
              <div className={`message ${msg.role}`}>
                {msg.content}
              </div>
              
              {msg.role === 'assistant' && msg.sources && msg.sources.length > 0 && (
                <div className="sources-expander" style={{ alignSelf: 'flex-start', maxWidth: '80%' }}>
                  <div 
                    className="sources-header" 
                    onClick={() => toggleSources(msg.id)}
                  >
                    <span>📄 Sources Used ({msg.sources.length})</span>
                    <span>{openSourcesId === msg.id ? '▼' : '▶'}</span>
                  </div>
                  
                  {openSourcesId === msg.id && (
                    <div className="sources-content">
                      {msg.sources.map((source, idx) => (
                        <div key={idx} className="source-item">
                          <div className="source-title">{source.filename}</div>
                          <div><strong>Chunk ID:</strong> {source.chunk_id}</div>
                          <div><strong>Score:</strong> {source.score.toFixed(4)}</div>
                          <div style={{ marginTop: '4px', fontStyle: 'italic', opacity: 0.8 }}>
                            "{source.preview}..."
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
          
          {isLoading && (
            <div className="message assistant" style={{ alignSelf: 'flex-start' }}>
              <div className="loading-dots">
                <span></span><span></span><span></span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="input-area">
          <div className="input-wrapper">
            <input
              type="text"
              className="chat-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSend()}
              placeholder="Ask a question..."
              disabled={isLoading}
            />
          </div>
          <button 
            className="send-btn" 
            onClick={handleSend} 
            disabled={isLoading || !input.trim()}
          >
            Send
          </button>
        </div>
      </div>
    </>
  );
}

export default App;
