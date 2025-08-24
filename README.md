# Intern Assignment Q8: Offline Evaluation

This assignment demonstrates an offline evaluation system that compares two different system prompts using 20 diverse user queries. The system measures response quality scores (1-5) and latency to determine which prompt strategy performs better.

## Features

- 📊 **Diverse Query Dataset** - 20 carefully selected queries across multiple categories
- � **System Prompt Comparison** - Tests two different prompting strategies (A vs B)
- � **Quality Scoring** - Automated evaluation on a 1-5 scale with multiple criteria
- ⏱️ **Latency Measurement** - Precise timing of response generation
- � **CSV Output** - Structured results for analysis and visualization
- 📊 **Statistical Analysis** - T-tests and Mann-Whitney U tests for significance
- � **Jupyter Visualization** - Interactive notebook with charts and insights
- 🎯 **Performance Recommendations** - Data-driven prompt selection guidance

## System Prompts

### Prompt A (Concise)
> "You are a helpful, accurate, and concise AI assistant. Provide clear, factual responses that directly address the user's question. Keep your answers focused and avoid unnecessary elaboration."

### Prompt B (Comprehensive)  
> "You are a knowledgeable and empathetic AI assistant. Provide comprehensive, thoughtful responses that not only answer the user's question but also anticipate follow-up needs. Include relevant context, examples, and practical advice when appropriate. Aim to be educational and supportive."

## Evaluation Methodology

### Query Categories
- **Factual** - Simple factual questions (e.g., "What is the capital of France?")
- **Technical** - Programming and technical topics (e.g., "Explain machine learning")
- **Practical** - How-to and instructional queries (e.g., "How to make cookies?")
- **Creative** - Creative writing requests (e.g., "Write a short story")
- **Analytical** - Complex analysis tasks (e.g., "Pros and cons of renewable energy")

### Scoring Criteria (1-5 Scale)
- **1 (Poor)** - Incorrect, unhelpful, or completely off-topic
- **2 (Below Average)** - Partially correct but missing key information
- **3 (Average)** - Correct but basic, meets minimum requirements
- **4 (Good)** - Comprehensive, accurate, and well-explained
- **5 (Excellent)** - Outstanding response that exceeds expectations

### Automatic Evaluation Factors
- Response length appropriateness for query complexity
- Presence of quality indicators (examples, explanations, context)
- Category-specific content evaluation
- Error detection and handling

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Get Gemini API Key:**
   - Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Copy the API key

3. **Create .env file:**
   ```bash
   # Create .env file in the project root
   GEMINI_API_KEY=your_actual_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

## Usage

### Run Complete Evaluation
```bash
python offline_evaluation.py
```

This will:
- Load 20 diverse queries from `evaluation_queries.csv`
- Test each query with both system prompts (A and B)
- Measure response quality scores and latency
- Save results to `evaluation_results.csv`
- Display summary statistics

### View Results and Visualizations
```bash
jupyter notebook evaluation_notebook.ipynb
```

The notebook provides:
- Data loading and quality checks
- Performance metric calculations
- Bar charts comparing mean scores and latency
- Box plots showing distribution patterns
- Statistical significance testing
- Category-wise performance analysis
- Final recommendations

### Quick Demo
```bash
python demo.py
```

Runs a quick demonstration with 3 sample queries to show the evaluation process.

## Files Structure

- `evaluation_queries.csv` - 20 diverse evaluation queries with categories
- `offline_evaluation.py` - Main evaluation script
- `evaluation_notebook.ipynb` - Jupyter notebook for visualization
- `evaluation_results.csv` - Generated results (after running evaluation)
- `src/` - Source code directory with LLM client and utilities
- `demo.py` - Quick demonstration script

## Example Results

```
� EVALUATION SUMMARY
====================================
Prompt A (Concise):
  � Average Score: 3.45/5
  ⏱️  Average Latency: 1,250ms

Prompt B (Comprehensive):
  📈 Average Score: 3.80/5  
  ⏱️  Average Latency: 1,680ms

🏆 Winner: Prompt B (Comprehensive) with 3.80 vs 3.45
```

## Test

Run the test script:
```bash
python -m pytest tests/ -v
```

## Technical Details

### Evaluation Pipeline
1. **Query Loading** - Reads diverse queries from CSV with metadata
2. **Prompt Application** - Applies system prompts to modify query context
3. **Response Generation** - Uses existing LLM client with caching and rate limiting
4. **Quality Assessment** - Automated scoring based on multiple criteria
5. **Latency Measurement** - High-precision timing of response generation
6. **Statistical Analysis** - Significance testing and comparative analysis

### Automated Scoring Algorithm
The evaluation uses a multi-factor scoring approach:

- **Base Score**: Starts at 3 (average)
- **Length Analysis**: Adjusts based on response length vs. expected complexity
- **Quality Indicators**: Detects explanatory language, examples, and structure
- **Category Matching**: Rewards category-appropriate content
- **Error Detection**: Penalizes error responses

### Statistical Methods
- **T-tests** for parametric comparison of means
- **Mann-Whitney U tests** for non-parametric comparison
- **Correlation analysis** between score and latency
- **Confidence intervals** for performance estimates

### Architecture

- `offline_evaluation.py` - Main evaluation engine with OfflineEvaluator class
- `evaluation_queries.csv` - Curated dataset of diverse queries
- `evaluation_notebook.ipynb` - Interactive analysis and visualization
- `src/llm_client.py` - LLM interface with caching and rate limiting
- `src/config.py` - Configuration and environment management

### Dependencies

- **Core**: pandas, numpy, scipy for data analysis
- **Visualization**: matplotlib, seaborn for plotting
- **LLM**: langchain-google-genai for Gemini integration
- **Notebook**: jupyter for interactive analysis
- **Testing**: pytest for unit tests

## Available Gemini Models

- `gemini-2.5-flash` - Latest and fastest (default)
- `gemini-1.5-flash` - Fast and efficient
- `gemini-1.5-pro` - More capable but slower
- `gemini-1.0-pro` - Legacy model

## Security

✅ API key is stored in `.env` file (not committed to git)  
✅ Uses official Google Generative AI Python client  
✅ Secure API calls with proper error handling  
✅ **Rate limiting protection** against API abuse  
✅ **Response caching** for cost optimization  
✅ **Structured evaluation** prevents bias and ensures reproducibility
