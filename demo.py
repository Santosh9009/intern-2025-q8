#!/usr/bin/env python3
"""
Demo script for Q8: Offline Evaluation
Demonstrates the offline evaluation system comparing two system prompts.
"""

import os
import sys
import time

def main():
    """Run the offline evaluation demo."""
    print("🚀 Q8 Offline Evaluation Demo")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists('src/main.py'):
        print("❌ Please run this script from the intern-2025-q8 directory")
        return
    
    # Check if API key is configured
    if not os.path.exists('.env'):
        print("⚠️  No .env file found. Please create one with your GEMINI_API_KEY")
        print("   Copy .env.example to .env and add your API key")
        return
    
    print("📋 This demo will:")
    print("   1. Show the evaluation queries CSV")
    print("   2. Run a subset evaluation (3 queries for demo)")
    print("   3. Generate results CSV")
    print("   4. Open the Jupyter notebook for visualization")
    print()
    
    # Show evaluation queries
    print("📊 Sample Evaluation Queries:")
    print("-" * 30)
    try:
        with open('evaluation_queries.csv', 'r') as f:
            lines = f.readlines()[:6]  # Show first 5 queries + header
            for i, line in enumerate(lines):
                if i == 0:
                    print(f"   {line.strip()} (HEADER)")
                else:
                    parts = line.strip().split(',')
                    query = parts[0].strip('"')
                    category = parts[1]
                    print(f"   {i}. {query[:50]}... [{category}]")
    except FileNotFoundError:
        print("   ❌ evaluation_queries.csv not found")
    
    print()
    response = input("🤔 Would you like to run a quick demo evaluation? (y/n): ")
    
    if response.lower() == 'y':
        print("\n🔄 Running demo evaluation with 3 sample queries...")
        
        # Run a subset evaluation for demo
        try:
            from offline_evaluation import OfflineEvaluator
            
            # Create a smaller demo CSV
            demo_queries = [
                '"What is the capital of France?",factual,1',
                '"Explain machine learning",technical,3',
                '"How to make cookies?",practical,2'
            ]
            
            with open('demo_queries.csv', 'w') as f:
                f.write('query,category,expected_complexity\n')
                for query in demo_queries:
                    f.write(query + '\n')
            
            # Run evaluation
            evaluator = OfflineEvaluator()
            results = evaluator.run_evaluation('demo_queries.csv', 'demo_results.csv')
            
            if results:
                print("\n✅ Demo evaluation completed!")
                print("📄 Results saved to demo_results.csv")
                print("📓 You can now open evaluation_notebook.ipynb to see visualizations")
            
        except Exception as e:
            print(f"\n❌ Demo evaluation failed: {e}")
            print("� Make sure your .env file has a valid GEMINI_API_KEY")
    
    print("\n📚 To run the full evaluation:")
    print("   python offline_evaluation.py")
    print("\n📓 To view results and visualizations:")
    print("   jupyter notebook evaluation_notebook.ipynb")
    print("\n🎯 System Prompts Being Compared:")
    print("   A (Concise): Focused, direct answers")
    print("   B (Comprehensive): Detailed, educational responses")
    
    print("\n" + "=" * 50)
    print("🏁 Demo completed!")

if __name__ == "__main__":
    main()
