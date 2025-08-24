from src.llm_client import ChatbotWithMemory
from src.config import env
from src.rate_limiter import RateLimitError

def main():
    """
    CLI Chatbot with memory that remembers the last 4 user-assistant turns.
    Includes rate limiting: 10 requests per minute maximum.
    Features LRU cache with TTL: max 50 entries, 5 min TTL for identical prompts.
    """
    print("=" * 60)
    print("🤖 Welcome to the CLI Chatbot with Memory & Cache!")
    print("💭 I'll remember our last 4 conversation turns.")
    print("⚡ Rate limit: 10 requests per minute")
    print("🗄️  Cache: LRU with 50 max entries, 5 min TTL")
    print("Type 'quit', 'exit', or 'bye' to end the conversation.")
    print("Type 'clear' to clear conversation memory.")
    print("Type 'history' to see conversation history.")
    print("Type 'status' to see rate limit status.")
    print("Type 'cache' to see cache statistics.")
    print("Type 'clear-cache' to clear response cache.")
    print("=" * 60)
    
    try:
        # Initialize the chatbot with memory
        print(f"🔧 Initializing with model: {env('GEMINI_MODEL')}")
        chatbot = ChatbotWithMemory()
        print("✅ Chatbot initialized successfully!\n")
        
        conversation_count = 0
        
        while True:
            try:
                # Get user input
                user_input = input("\n👤 You: ").strip()
                
                # Handle special commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("\n👋 Goodbye! Thanks for chatting!")
                    break
                    
                elif user_input.lower() == 'clear':
                    chatbot.clear_memory()
                    conversation_count = 0
                    print(" Conversation memory cleared!")
                    continue
                    
                elif user_input.lower() == 'history':
                    history = chatbot.get_conversation_history()
                    if not history:
                        print("📜 No conversation history yet.")
                    else:
                        print("\n📜 Conversation History:")
                        print("-" * 40)
                        for i, msg in enumerate(history, 1):
                            if hasattr(msg, 'content'):
                                role = "👤 You" if msg.__class__.__name__ == "HumanMessage" else "🤖 Assistant"
                                content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                                print(f"{i}. {role}: {content}")
                        print("-" * 40)
                    continue
                    
                elif user_input.lower() == 'status':
                    status = chatbot.get_rate_limit_status()
                    print("\n⚡ Rate Limit Status:")
                    print("-" * 40)
                    print(f"Requests per minute: {status['requests_per_minute']}")
                    print(f"Available tokens: {status['available_tokens']}")
                    print(f"Capacity: {status['capacity']}")
                    if status['time_until_next_token'] > 0:
                        print(f"Next token in: {status['time_until_next_token']:.1f} seconds")
                    else:
                        print("Next token: Available now")
                    print("-" * 40)
                    continue
                
                elif user_input.lower() == 'cache':
                    stats = chatbot.get_cache_stats()
                    print("\n🗄️  Cache Statistics:")
                    print("-" * 40)
                    print(f"Cache size: {stats['size']}/{stats['max_size']} entries")
                    print(f"Hit rate: {stats['hit_rate']}%")
                    print(f"Cache hits: {stats['hits']}")
                    print(f"Cache misses: {stats['misses']}")
                    print(f"TTL: {stats['ttl_seconds']} seconds (5 minutes)")
                    print("-" * 40)
                    continue
                
                elif user_input.lower() == 'clear-cache':
                    chatbot.clear_cache()
                    print("🗑️  Response cache cleared!")
                    continue
                    
                elif not user_input:
                    print("⚠️  Please enter a message or 'quit' to exit.")
                    continue
                
                # Get response from chatbot
                print("🤖 Assistant: ", end="", flush=True)
                
                # Track cache stats before the request
                stats_before = chatbot.get_cache_stats()
                hits_before = stats_before['hits']
                
                response = chatbot.chat(user_input)
                
                # Check if this was a cache hit
                stats_after = chatbot.get_cache_stats()
                hits_after = stats_after['hits']
                was_cache_hit = hits_after > hits_before
                
                print(response)
                
                conversation_count += 1
                
                # Show memory status and cache info
                history_length = len(chatbot.get_conversation_history())
                turns = history_length // 2  # Each turn has user + assistant message
                if turns >= 4:
                    memory_status = "Remembering last 4 turns (older messages forgotten)"
                else:
                    memory_status = f"Remembering {turns} turn(s)"
                
                cache_info = "📋 (cached response)" if was_cache_hit else "🌐 (new API call)"
                print(f"💭 Memory: {memory_status}")
                print(f"{cache_info} | Cache: {stats_after['hit_rate']}% hit rate")
                    
            except RateLimitError as e:
                print(f"\n🚫 {e.message}")
                print("⏱️  You can check rate limit status with 'status' command.")
                continue
            except KeyboardInterrupt:
                print("\n\n⚠️  Interrupted by user. Type 'quit' to exit gracefully.")
                continue
            except Exception as e:
                print(f"\n❌ Error during chat: {e}")
                print("🔄 Please try again or type 'quit' to exit.")
                continue
                
    except Exception as e:
        print(f"❌ Error initializing chatbot: {e}")
        print("🔧 Please check your configuration and try again.")

if __name__ == "__main__":
    main()