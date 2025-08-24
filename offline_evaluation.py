import csv
import time
import json
import random
from typing import List, Dict
from dataclasses import dataclass
from src.llm_client import ChatbotWithMemory
from src.config import env

@dataclass
class EvaluationResult:
    query: str
    prompt_version: str
    response: str
    score: int
    latency_ms: float
    category: str
    expected_complexity: int

class OfflineEvaluator:
    """
    Offline evaluation system for comparing different system prompts.
    Runs diverse user queries through two different prompt strategies.
    """
    
    def __init__(self):
        self.system_prompts = {
            "A": """You are a helpful, accurate, and concise AI assistant. 
Provide clear, factual responses that directly address the user's question. 
Keep your answers focused and avoid unnecessary elaboration.""",
            
            "B": """You are a knowledgeable and empathetic AI assistant. 
Provide comprehensive, thoughtful responses that not only answer the user's question 
but also anticipate follow-up needs. Include relevant context, examples, and 
practical advice when appropriate. Aim to be educational and supportive."""
        }
        
        self.evaluation_criteria = {
            1: "Poor - Incorrect, unhelpful, or completely off-topic",
            2: "Below Average - Partially correct but missing key information",
            3: "Average - Correct but basic, meets minimum requirements",
            4: "Good - Comprehensive, accurate, and well-explained",
            5: "Excellent - Outstanding response that exceeds expectations"
        }
    
    def load_queries(self, csv_file: str) -> List[Dict]:
        """Load evaluation queries from CSV file."""
        queries = []
        try:
            with open(csv_file, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    queries.append({
                        'query': row['query'].strip('"'),
                        'category': row['category'],
                        'expected_complexity': int(row['expected_complexity'])
                    })
        except Exception as e:
            print(f"Error loading queries: {e}")
            return []
        
        return queries
    
    def get_response_with_system_prompt(self, query: str, system_prompt: str) -> tuple[str, float]:
        """
        Get response from chatbot with a specific system prompt.
        Returns (response, latency_ms)
        """
        # Create a fresh chatbot instance for each evaluation
        chatbot = ChatbotWithMemory()
        
        # Modify the query to include system prompt context
        modified_query = f"System instruction: {system_prompt}\n\nUser query: {query}"
        
        start_time = time.time()
        try:
            response = chatbot.chat(modified_query)
            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000
            return response, latency_ms
        except Exception as e:
            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000
            return f"Error: {str(e)}", latency_ms
    
    def evaluate_response(self, query: str, response: str, category: str, expected_complexity: int) -> int:
        """
        Evaluate response quality on a scale of 1-5.
        This is a simplified automatic evaluation. In practice, 
        you might use human evaluators or more sophisticated metrics.
        """
        # Simple heuristic-based evaluation
        score = 3  # Start with average
        
        # Check for error responses
        if response.startswith("Error:"):
            return 1
        
        # Length-based scoring (adjusted for complexity)
        response_length = len(response.split())
        expected_length_ranges = {
            1: (10, 50),    # Simple factual questions
            2: (20, 100),   # Moderate complexity
            3: (30, 150),   # Average complexity
            4: (50, 200),   # High complexity
            5: (75, 300)    # Very high complexity
        }
        
        min_len, max_len = expected_length_ranges.get(expected_complexity, (30, 150))
        
        if response_length < min_len:
            score -= 1  # Too brief
        elif response_length > max_len * 2:
            score -= 1  # Too verbose
        elif min_len <= response_length <= max_len:
            score += 1  # Good length
        
        # Content quality indicators
        quality_indicators = [
            "example", "for instance", "specifically", "because", "therefore",
            "however", "additionally", "furthermore", "in other words",
            "it's important", "consider", "typically", "generally"
        ]
        
        response_lower = response.lower()
        quality_count = sum(1 for indicator in quality_indicators if indicator in response_lower)
        
        if quality_count >= 3:
            score += 1
        elif quality_count == 0:
            score -= 1
        
        # Category-specific adjustments
        if category == "creative":
            if any(word in response_lower for word in ["imagination", "creative", "story", "poem", "artistic"]):
                score += 1
        elif category == "technical":
            if any(word in response_lower for word in ["algorithm", "system", "process", "method", "technology"]):
                score += 1
        elif category == "practical":
            if any(word in response_lower for word in ["step", "first", "then", "next", "follow", "procedure"]):
                score += 1
        
        # Ensure score is within bounds
        return max(1, min(5, score))
    
    def run_evaluation(self, csv_file: str, output_file: str = "evaluation_results.csv"):
        """
        Run complete offline evaluation comparing system prompts A and B.
        """
        print("🔬 Starting Offline Evaluation...")
        print("=" * 60)
        
        # Load queries
        queries = self.load_queries(csv_file)
        if not queries:
            print("❌ No queries loaded. Check your CSV file.")
            return
        
        print(f"📊 Loaded {len(queries)} evaluation queries")
        print(f"🤖 Testing with prompts A and B")
        print(f"📝 Results will be saved to: {output_file}")
        print("-" * 60)
        
        results = []
        total_evaluations = len(queries) * 2  # 2 prompts per query
        current_eval = 0
        
        for query_data in queries:
            query = query_data['query']
            category = query_data['category']
            expected_complexity = query_data['expected_complexity']
            
            print(f"\n📝 Query: {query[:60]}...")
            print(f"   Category: {category}, Complexity: {expected_complexity}")
            
            # Test both system prompts
            for prompt_version in ['A', 'B']:
                current_eval += 1
                progress = (current_eval / total_evaluations) * 100
                
                print(f"   Testing prompt {prompt_version}... ({progress:.1f}%)")
                
                try:
                    # Get response and measure latency
                    response, latency_ms = self.get_response_with_system_prompt(
                        query, self.system_prompts[prompt_version]
                    )
                    
                    # Evaluate response quality
                    score = self.evaluate_response(query, response, category, expected_complexity)
                    
                    # Store result
                    result = EvaluationResult(
                        query=query,
                        prompt_version=prompt_version,
                        response=response,
                        score=score,
                        latency_ms=latency_ms,
                        category=category,
                        expected_complexity=expected_complexity
                    )
                    results.append(result)
                    
                    print(f"     Score: {score}/5, Latency: {latency_ms:.1f}ms")
                    
                    # Small delay to be respectful to API
                    time.sleep(0.5)
                    
                except Exception as e:
                    print(f"     ❌ Error: {e}")
                    # Add error result
                    result = EvaluationResult(
                        query=query,
                        prompt_version=prompt_version,
                        response=f"Error: {str(e)}",
                        score=1,
                        latency_ms=0,
                        category=category,
                        expected_complexity=expected_complexity
                    )
                    results.append(result)
        
        # Save results to CSV
        self.save_results(results, output_file)
        
        # Print summary
        self.print_summary(results)
        
        return results
    
    def save_results(self, results: List[EvaluationResult], output_file: str):
        """Save evaluation results to CSV file."""
        try:
            with open(output_file, 'w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow([
                    'query', 'prompt_version', 'score', 'latency_ms', 
                    'category', 'expected_complexity', 'response'
                ])
                
                for result in results:
                    writer.writerow([
                        result.query,
                        result.prompt_version,
                        result.score,
                        result.latency_ms,
                        result.category,
                        result.expected_complexity,
                        result.response[:500] + "..." if len(result.response) > 500 else result.response
                    ])
            
            print(f"\n✅ Results saved to: {output_file}")
            
        except Exception as e:
            print(f"\n❌ Error saving results: {e}")
    
    def print_summary(self, results: List[EvaluationResult]):
        """Print evaluation summary statistics."""
        print("\n" + "=" * 60)
        print("📊 EVALUATION SUMMARY")
        print("=" * 60)
        
        # Group results by prompt version
        prompt_a_results = [r for r in results if r.prompt_version == 'A']
        prompt_b_results = [r for r in results if r.prompt_version == 'B']
        
        # Calculate averages
        def calc_averages(prompt_results):
            if not prompt_results:
                return 0, 0
            avg_score = sum(r.score for r in prompt_results) / len(prompt_results)
            avg_latency = sum(r.latency_ms for r in prompt_results) / len(prompt_results)
            return avg_score, avg_latency
        
        a_score, a_latency = calc_averages(prompt_a_results)
        b_score, b_latency = calc_averages(prompt_b_results)
        
        print(f"Prompt A (Concise):")
        print(f"  📈 Average Score: {a_score:.2f}/5")
        print(f"  ⏱️  Average Latency: {a_latency:.1f}ms")
        print()
        print(f"Prompt B (Comprehensive):")
        print(f"  📈 Average Score: {b_score:.2f}/5")
        print(f"  ⏱️  Average Latency: {b_latency:.1f}ms")
        print()
        
        # Determine winner
        if a_score > b_score:
            print(f"🏆 Winner: Prompt A (Concise) with {a_score:.2f} vs {b_score:.2f}")
        elif b_score > a_score:
            print(f"🏆 Winner: Prompt B (Comprehensive) with {b_score:.2f} vs {a_score:.2f}")
        else:
            print(f"🤝 Tie: Both prompts scored {a_score:.2f}")
        
        print(f"\n📊 Total evaluations: {len(results)}")
        print(f"📝 Unique queries: {len(results) // 2}")
        print("=" * 60)

def main():
    """Run the offline evaluation."""
    evaluator = OfflineEvaluator()
    
    # Check if queries file exists
    queries_file = "evaluation_queries.csv"
    try:
        with open(queries_file, 'r') as f:
            pass
    except FileNotFoundError:
        print(f"❌ Query file '{queries_file}' not found.")
        print("Please ensure the evaluation_queries.csv file exists.")
        return
    
    # Run evaluation
    results = evaluator.run_evaluation(queries_file)
    
    if results:
        print("\n🎉 Evaluation completed successfully!")
        print("📓 You can now use the evaluation_notebook.ipynb to visualize results.")
    else:
        print("\n❌ Evaluation failed. Please check your configuration.")

if __name__ == "__main__":
    main()
