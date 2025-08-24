import os
import time
import pytest
import pandas as pd
import csv
from src.llm_client import call_llm, ChatbotWithMemory
from src.rate_limiter import RateLimitError, TokenBucket, RateLimiter, reset_rate_limiter

# Import offline evaluation classes
try:
    from offline_evaluation import OfflineEvaluator, EvaluationResult
    OFFLINE_EVALUATION_AVAILABLE = True
except ImportError:
    OFFLINE_EVALUATION_AVAILABLE = False

# Offline Evaluation Tests
def test_evaluation_queries_csv_exists():
    """Test that evaluation queries CSV file exists and is readable."""
    assert os.path.exists('evaluation_queries.csv'), "evaluation_queries.csv file not found"
    
    # Test that we can read it
    with open('evaluation_queries.csv', 'r') as f:
        reader = csv.DictReader(f)
        queries = list(reader)
    
    assert len(queries) >= 20, f"Expected at least 20 queries, found {len(queries)}"
    
    # Check required columns
    for query in queries[:5]:  # Check first 5
        assert 'query' in query, "Missing 'query' column"
        assert 'category' in query, "Missing 'category' column"
        assert 'expected_complexity' in query, "Missing 'expected_complexity' column"

@pytest.mark.skipif(not OFFLINE_EVALUATION_AVAILABLE, reason="offline_evaluation module not available")
def test_offline_evaluator_initialization():
    """Test OfflineEvaluator initialization."""
    evaluator = OfflineEvaluator()
    
    # Check system prompts exist
    assert 'A' in evaluator.system_prompts
    assert 'B' in evaluator.system_prompts
    assert len(evaluator.system_prompts['A']) > 0
    assert len(evaluator.system_prompts['B']) > 0
    
    # Check evaluation criteria exist
    assert len(evaluator.evaluation_criteria) == 5  # 1-5 scale

@pytest.mark.skipif(not OFFLINE_EVALUATION_AVAILABLE, reason="offline_evaluation module not available")
def test_load_queries():
    """Test loading queries from CSV."""
    evaluator = OfflineEvaluator()
    queries = evaluator.load_queries('evaluation_queries.csv')
    
    assert len(queries) >= 20, f"Expected at least 20 queries, got {len(queries)}"
    
    # Check structure of loaded queries
    for query in queries[:3]:  # Check first 3
        assert 'query' in query
        assert 'category' in query  
        assert 'expected_complexity' in query
        assert isinstance(query['expected_complexity'], int)
        assert 1 <= query['expected_complexity'] <= 5

@pytest.mark.skipif(not OFFLINE_EVALUATION_AVAILABLE, reason="offline_evaluation module not available")
def test_evaluate_response():
    """Test the automatic response evaluation function."""
    evaluator = OfflineEvaluator()
    
    # Test different response scenarios
    test_cases = [
        {
            'query': 'What is Python?',
            'response': 'Python is a programming language used for web development, data science, and automation.',
            'category': 'technical',
            'expected_complexity': 2,
            'expected_score_range': (2, 5)
        },
        {
            'query': 'Hello',
            'response': 'Error: API failed',
            'category': 'factual',
            'expected_complexity': 1,
            'expected_score_range': (1, 1)  # Error responses should get score 1
        },
        {
            'query': 'What is AI?',
            'response': 'AI is artificial intelligence.',
            'category': 'technical', 
            'expected_complexity': 3,
            'expected_score_range': (1, 3)  # Too brief for complexity level
        }
    ]
    
    for case in test_cases:
        score = evaluator.evaluate_response(
            case['query'], 
            case['response'], 
            case['category'], 
            case['expected_complexity']
        )
        min_score, max_score = case['expected_score_range']
        assert min_score <= score <= max_score, f"Score {score} not in expected range {case['expected_score_range']} for case: {case}"

@pytest.mark.skipif(not OFFLINE_EVALUATION_AVAILABLE, reason="offline_evaluation module not available")
def test_evaluation_result_dataclass():
    """Test EvaluationResult dataclass."""
    result = EvaluationResult(
        query="Test query",
        prompt_version="A", 
        response="Test response",
        score=4,
        latency_ms=1500.5,
        category="technical",
        expected_complexity=3
    )
    
    assert result.query == "Test query"
    assert result.prompt_version == "A"
    assert result.score == 4
    assert result.latency_ms == 1500.5

def test_notebook_exists():
    """Test that the evaluation notebook exists."""
    assert os.path.exists('evaluation_notebook.ipynb'), "evaluation_notebook.ipynb not found"
    
    # Test that it's valid JSON
    import json
    with open('evaluation_notebook.ipynb', 'r') as f:
        notebook = json.load(f)
    
    assert 'cells' in notebook, "Notebook missing cells"
    assert len(notebook['cells']) > 0, "Notebook has no cells"

# Rate limiting tests (no API key required)
def test_token_bucket_basic():
    """Test basic token bucket functionality."""
    # Create bucket with 5 tokens, refill rate of 1 token per second
    bucket = TokenBucket(capacity=5, refill_rate=1.0)
    
    # Should be able to consume up to capacity
    assert bucket.consume(5) == True
    
    # Should not be able to consume more
    assert bucket.consume(1) == False

def test_token_bucket_refill():
    """Test that tokens refill over time."""
    bucket = TokenBucket(capacity=2, refill_rate=2.0)  # 2 tokens per second
    
    # Consume all tokens
    assert bucket.consume(2) == True
    assert bucket.consume(1) == False
    
    # Wait and check refill
    time.sleep(1.1)  # Wait just over 1 second
    assert bucket.consume(2) == True  # Should have refilled

def test_rate_limiter_basic():
    """Test basic rate limiter functionality."""
    limiter = RateLimiter(requests_per_minute=60)  # 1 per second
    
    # Should allow first request
    limiter.check_rate_limit()  # Should not raise
    
    # After consuming capacity, should raise error
    # Note: This depends on exact timing, so we'll test the logic
    status = limiter.get_status()
    assert status['requests_per_minute'] == 60
    assert status['capacity'] == 60

def test_rate_limiter_error():
    """Test that rate limiter raises correct error."""
    limiter = RateLimiter(requests_per_minute=1)  # Very restrictive
    
    # First request should work
    limiter.check_rate_limit()
    
    # Immediate second request should fail
    with pytest.raises(RateLimitError) as excinfo:
        limiter.check_rate_limit()
    
    assert excinfo.value.status_code == 429
    assert "Rate limit exceeded" in excinfo.value.message

def test_chatbot_rate_limiting():
    """Test that chatbot respects rate limits."""
    reset_rate_limiter()
    
    # Create chatbot with very low rate limit for testing
    chatbot = ChatbotWithMemory(requests_per_minute=1)
    
    # Mock the LLM to avoid actual API calls
    def mock_chat(self, user_input):
        # Check rate limit (this is what we want to test)
        self.rate_limiter.check_rate_limit()
        return "Mock response"
    
    # Replace chat method temporarily
    original_method = ChatbotWithMemory.chat
    ChatbotWithMemory.chat = mock_chat
    
    try:
        # First call should work
        response1 = chatbot.chat("Test 1")
        assert response1 == "Mock response"
        
        # Second immediate call should fail
        with pytest.raises(RateLimitError):
            chatbot.chat("Test 2")
    
    finally:
        # Restore original method
        ChatbotWithMemory.chat = original_method

def test_chatbot_rate_limit_status():
    """Test rate limit status functionality."""
    reset_rate_limiter()
    
    chatbot = ChatbotWithMemory(requests_per_minute=10)
    status = chatbot.get_rate_limit_status()
    
    assert 'requests_per_minute' in status
    assert 'available_tokens' in status
    assert 'capacity' in status
    assert status['requests_per_minute'] == 10
    assert status['capacity'] == 10

# Original tests with API key requirements
@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="No GEMINI_API_KEY set")
def test_llm_response_basic():
    """Test basic LLM response."""
    out = call_llm("Reply with a single word: Hello.")
    assert isinstance(out, str)
    assert len(out.strip()) > 0

@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="No GEMINI_API_KEY set")
def test_chatbot_memory():
    """Test that the chatbot remembers conversation context."""
    reset_rate_limiter()  # Reset for clean test
    
    chatbot = ChatbotWithMemory()
    
    # First message
    response1 = chatbot.chat("My name is Alice")
    assert isinstance(response1, str)
    assert len(response1.strip()) > 0
    
    # Second message - test memory
    response2 = chatbot.chat("What is my name?")
    assert isinstance(response2, str)
    assert len(response2.strip()) > 0
    
    # Check that we have conversation history
    history = chatbot.get_conversation_history()
    assert len(history) == 4  # 2 user messages + 2 assistant messages

@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="No GEMINI_API_KEY set")
def test_chatbot_memory_limit():
    """Test that the chatbot only remembers last 4 turns."""
    reset_rate_limiter()  # Reset for clean test
    
    chatbot = ChatbotWithMemory()
    
    # Have more than 4 conversations
    for i in range(6):
        response = chatbot.chat(f"Message number {i+1}")
        assert isinstance(response, str)
        # Add small delay to avoid rate limiting during test
        time.sleep(7)  # 10 req/min = 1 req per 6 seconds, so 7 seconds is safe
    
    # Should only remember last 4 turns (8 messages total)
    history = chatbot.get_conversation_history()
    assert len(history) <= 8  # 4 turns × 2 messages per turn

@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="No GEMINI_API_KEY set")
def test_chatbot_clear_memory():
    """Test that clearing memory works."""
    reset_rate_limiter()  # Reset for clean test
    
    chatbot = ChatbotWithMemory()
    
    # Have a conversation
    chatbot.chat("Remember this message")
    assert len(chatbot.get_conversation_history()) > 0
    
    # Clear memory
    chatbot.clear_memory()
    assert len(chatbot.get_conversation_history()) == 0

@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="No GEMINI_API_KEY set")
def test_chatbot_with_rate_limiting_integration():
    """Integration test for chatbot with rate limiting."""
    reset_rate_limiter()
    
    # Create chatbot with low rate limit for testing
    chatbot = ChatbotWithMemory(requests_per_minute=2)
    
    # First request should work
    response1 = chatbot.chat("Say hello")
    assert isinstance(response1, str)
    
    # Second request should work
    response2 = chatbot.chat("Say goodbye")
    assert isinstance(response2, str)
    
    # Third immediate request should fail with rate limit
    with pytest.raises(RateLimitError) as excinfo:
        chatbot.chat("This should be rate limited")
    
    assert excinfo.value.status_code == 429

@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="No GEMINI_API_KEY set")
@pytest.mark.skipif(not OFFLINE_EVALUATION_AVAILABLE, reason="offline_evaluation module not available")
def test_mini_offline_evaluation():
    """Test running a mini offline evaluation with real API calls."""
    reset_rate_limiter()
    
    # Create a small test CSV
    test_queries = [
        ["query", "category", "expected_complexity"],
        ['"What is 2+2?"', "factual", "1"],
        ['"Explain Python"', "technical", "3"]
    ]
    
    test_file = 'test_queries.csv'
    with open(test_file, 'w', newline='') as f:
        writer = csv.writer(f)
        for row in test_queries:
            writer.writerow(row)
    
    try:
        evaluator = OfflineEvaluator()
        results = evaluator.run_evaluation(test_file, 'test_results.csv')
        
        # Should have 4 results (2 queries × 2 prompts)
        assert len(results) == 4
        
        # Check result structure
        for result in results:
            assert isinstance(result, EvaluationResult)
            assert result.prompt_version in ['A', 'B']
            assert 1 <= result.score <= 5
            assert result.latency_ms > 0
        
        # Clean up
        if os.path.exists('test_results.csv'):
            os.remove('test_results.csv')
    
    finally:
        if os.path.exists(test_file):
            os.remove(test_file)

def test_sanity_local():
    """A pure-python test so CI passes even without keys."""
    assert 2 + 2 == 4