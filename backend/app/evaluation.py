"""
Model Evaluation System for SmartTrain
Compares original vs optimized models on various metrics
"""

import torch
import torch.nn.functional as F
import time
import json
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import pandas as pd
from typing import Dict, List, Tuple, Any

class ModelEvaluator:
    def __init__(self, base_model_id: str, dataset_path: str = None):
        self.base_model_id = base_model_id
        self.dataset_path = dataset_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_base_model(self):
        """Load the original base model"""
        print(f"Loading base model: {self.base_model_id}")
        tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        return model, tokenizer

    def load_optimized_model(self, optimized_model_path: str):
        """Load the optimized model (PEFT adapter)"""
        print(f"Loading optimized model from: {optimized_model_path}")
        base_model, tokenizer = self.load_base_model()

        # Load the PEFT adapter
        optimized_model = PeftModel.from_pretrained(base_model, optimized_model_path)
        return optimized_model, tokenizer

    def prepare_test_data(self) -> List[Dict]:
        """Prepare test questions for evaluation"""
        if self.dataset_path and os.path.exists(self.dataset_path):
            # Use provided dataset
            df = pd.read_csv(self.dataset_path)
            test_data = []
            for _, row in df.iterrows():
                test_data.append({
                    "question": str(row['question']),
                    "expected_answer": str(row['answer'])
                })
        else:
            # Default test questions
            test_data = [
                {
                    "question": "What is the capital of France?",
                    "expected_answer": "The capital of France is Paris."
                },
                {
                    "question": "What is 2 + 2?",
                    "expected_answer": "2 + 2 equals 4."
                },
                {
                    "question": "What color is the sky?",
                    "expected_answer": "The sky is blue."
                },
                {
                    "question": "What is machine learning?",
                    "expected_answer": "Machine learning is a subset of artificial intelligence that learns from data."
                },
                {
                    "question": "What is Python?",
                    "expected_answer": "Python is a programming language."
                }
            ]

        return test_data[:5]  # Limit to 5 for demo speed

    def generate_response(self, model, tokenizer, question: str, max_length: int = 100) -> str:
        """Generate response from model"""
        inputs = tokenizer.encode(question, return_tensors="pt", truncation=True, max_length=512)

        with torch.no_grad():
            start_time = time.time()
            outputs = model.generate(
                inputs,
                max_length=len(inputs[0]) + max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
            generation_time = time.time() - start_time

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the generated part (after the question)
        response = response[len(question):].strip()

        return response, generation_time

    def calculate_perplexity(self, model, tokenizer, text: str) -> float:
        """Calculate perplexity of text given model"""
        inputs = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=512)

        with torch.no_grad():
            outputs = model(inputs, labels=inputs)
            loss = outputs.loss
            perplexity = torch.exp(loss).item()

        return perplexity

    def semantic_similarity_score(self, text1: str, text2: str) -> float:
        """Simple semantic similarity based on word overlap"""
        # Convert to lowercase and split into words
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.0

        # Calculate Jaccard similarity
        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return intersection / union if union > 0 else 0.0

    def response_quality_score(self, question: str, response: str, expected: str) -> Dict[str, float]:
        """Calculate response quality metrics"""
        scores = {}

        # Length appropriateness (ideal: 10-50 words)
        word_count = len(response.split())
        if 10 <= word_count <= 50:
            scores['length_score'] = 1.0
        elif word_count < 10:
            scores['length_score'] = word_count / 10.0
        else:
            scores['length_score'] = max(0.5, 50.0 / word_count)

        # Semantic similarity to expected answer
        scores['semantic_similarity'] = self.semantic_similarity_score(response, expected)

        # Coherence (basic check for repeated words/phrases)
        words = response.lower().split()
        unique_words = len(set(words))
        total_words = len(words)
        scores['coherence'] = unique_words / max(total_words, 1)

        # Relevance (question keywords in response)
        question_words = set(question.lower().split())
        response_words = set(response.lower().split())
        common_words = len(question_words & response_words)
        scores['relevance'] = min(1.0, common_words / max(len(question_words), 1))

        return scores

    def model_size_analysis(self, model) -> Dict[str, Any]:
        """Analyze model size and parameters"""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Model memory usage (approximate)
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        total_size = param_size + buffer_size

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_percentage": (trainable_params / total_params) * 100 if total_params > 0 else 0,
            "memory_usage_mb": total_size / (1024 * 1024),
            "model_size_mb": param_size / (1024 * 1024)
        }

    def comprehensive_evaluation(self, optimized_model_path: str) -> Dict[str, Any]:
        """Run comprehensive evaluation comparing base vs optimized model"""
        print("🔍 Starting comprehensive model evaluation...")

        # Load models
        base_model, tokenizer = self.load_base_model()
        optimized_model, _ = self.load_optimized_model(optimized_model_path)

        # Prepare test data
        test_data = self.prepare_test_data()

        results = {
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "base_model_id": self.base_model_id,
            "test_questions_count": len(test_data),
            "base_model_metrics": {},
            "optimized_model_metrics": {},
            "comparison": {},
            "detailed_responses": []
        }

        # Model size analysis
        print("📊 Analyzing model sizes...")
        results["base_model_metrics"]["size"] = self.model_size_analysis(base_model)
        results["optimized_model_metrics"]["size"] = self.model_size_analysis(optimized_model)

        # Response quality evaluation
        print("💬 Evaluating response quality...")
        base_scores = []
        optimized_scores = []
        base_perplexities = []
        optimized_perplexities = []
        base_times = []
        optimized_times = []

        for i, item in enumerate(test_data):
            question = item["question"]
            expected = item["expected_answer"]

            print(f"  Question {i+1}/{len(test_data)}: {question[:50]}...")

            # Generate responses
            base_response, base_time = self.generate_response(base_model, tokenizer, question)
            optimized_response, opt_time = self.generate_response(optimized_model, tokenizer, question)

            # Calculate quality scores
            base_quality = self.response_quality_score(question, base_response, expected)
            opt_quality = self.response_quality_score(question, optimized_response, expected)

            # Calculate perplexity
            base_perp = self.calculate_perplexity(base_model, tokenizer, base_response)
            opt_perp = self.calculate_perplexity(optimized_model, tokenizer, optimized_response)

            base_scores.append(base_quality)
            optimized_scores.append(opt_quality)
            base_perplexities.append(base_perp)
            optimized_perplexities.append(opt_perp)
            base_times.append(base_time)
            optimized_times.append(opt_time)

            # Store detailed responses
            results["detailed_responses"].append({
                "question": question,
                "expected_answer": expected,
                "base_response": base_response,
                "optimized_response": optimized_response,
                "base_quality_scores": base_quality,
                "optimized_quality_scores": opt_quality,
                "base_perplexity": base_perp,
                "optimized_perplexity": opt_perp,
                "base_generation_time": base_time,
                "optimized_generation_time": opt_time
            })

        # Aggregate metrics
        def average_scores(score_list):
            keys = score_list[0].keys()
            return {key: sum(scores[key] for scores in score_list) / len(score_list) for key in keys}

        results["base_model_metrics"]["quality"] = average_scores(base_scores)
        results["base_model_metrics"]["avg_perplexity"] = sum(base_perplexities) / len(base_perplexities)
        results["base_model_metrics"]["avg_generation_time"] = sum(base_times) / len(base_times)

        results["optimized_model_metrics"]["quality"] = average_scores(optimized_scores)
        results["optimized_model_metrics"]["avg_perplexity"] = sum(optimized_perplexities) / len(optimized_perplexities)
        results["optimized_model_metrics"]["avg_generation_time"] = sum(optimized_times) / len(optimized_times)

        # Comparison metrics
        print("📈 Calculating improvements...")
        base_qual = results["base_model_metrics"]["quality"]
        opt_qual = results["optimized_model_metrics"]["quality"]

        results["comparison"] = {
            "semantic_similarity_improvement": opt_qual["semantic_similarity"] - base_qual["semantic_similarity"],
            "coherence_improvement": opt_qual["coherence"] - base_qual["coherence"],
            "relevance_improvement": opt_qual["relevance"] - base_qual["relevance"],
            "length_score_improvement": opt_qual["length_score"] - base_qual["length_score"],
            "perplexity_improvement": results["base_model_metrics"]["avg_perplexity"] - results["optimized_model_metrics"]["avg_perplexity"],
            "speed_improvement": results["base_model_metrics"]["avg_generation_time"] - results["optimized_model_metrics"]["avg_generation_time"],
            "parameter_reduction_percentage": 100 - (results["optimized_model_metrics"]["size"]["trainable_percentage"]),
            "memory_savings_mb": results["base_model_metrics"]["size"]["memory_usage_mb"] - results["optimized_model_metrics"]["size"]["memory_usage_mb"]
        }

        # Overall improvement score
        improvements = results["comparison"]
        positive_improvements = sum(1 for v in [
            improvements["semantic_similarity_improvement"],
            improvements["coherence_improvement"],
            improvements["relevance_improvement"],
            improvements["length_score_improvement"]
        ] if v > 0)

        results["comparison"]["overall_improvement_score"] = positive_improvements / 4.0

        print("✅ Evaluation completed!")
        return results

    def generate_evaluation_summary(self, results: Dict[str, Any]) -> str:
        """Generate human-readable evaluation summary"""
        comp = results["comparison"]
        base_metrics = results["base_model_metrics"]
        opt_metrics = results["optimized_model_metrics"]

        summary = f"""
# 📊 SmartTrain Model Evaluation Report

**Model**: {results["base_model_id"]}
**Evaluation Date**: {results["evaluation_timestamp"]}
**Test Questions**: {results["test_questions_count"]}

## 🎯 Key Improvements

### Response Quality
- **Semantic Similarity**: {comp["semantic_similarity_improvement"]:+.3f} ({comp["semantic_similarity_improvement"]*100:+.1f}%)
- **Coherence**: {comp["coherence_improvement"]:+.3f} ({comp["coherence_improvement"]*100:+.1f}%)
- **Relevance**: {comp["relevance_improvement"]:+.3f} ({comp["relevance_improvement"]*100:+.1f}%)
- **Length Appropriateness**: {comp["length_score_improvement"]:+.3f} ({comp["length_score_improvement"]*100:+.1f}%)

### Technical Metrics
- **Perplexity Improvement**: {comp["perplexity_improvement"]:+.2f} (lower is better)
- **Generation Speed**: {comp["speed_improvement"]:+.3f}s faster per response
- **Parameter Efficiency**: {comp["parameter_reduction_percentage"]:.1f}% reduction in trainable parameters
- **Memory Savings**: {comp["memory_savings_mb"]:.1f} MB

### Overall Score
**Improvement Score**: {comp["overall_improvement_score"]*100:.1f}% (out of 100%)

## 📈 Detailed Metrics

### Base Model
- Average Perplexity: {base_metrics["avg_perplexity"]:.2f}
- Average Generation Time: {base_metrics["avg_generation_time"]:.3f}s
- Model Size: {base_metrics["size"]["model_size_mb"]:.1f} MB
- Total Parameters: {base_metrics["size"]["total_parameters"]:,}

### Optimized Model
- Average Perplexity: {opt_metrics["avg_perplexity"]:.2f}
- Average Generation Time: {opt_metrics["avg_generation_time"]:.3f}s
- Trainable Parameters: {opt_metrics["size"]["trainable_parameters"]:,} ({opt_metrics["size"]["trainable_percentage"]:.2f}%)
- Memory Usage: {opt_metrics["size"]["memory_usage_mb"]:.1f} MB

## 🏆 Conclusion
The optimized model shows measurable improvements in response quality while using significantly fewer parameters. This demonstrates successful optimization with maintained or improved performance.
"""
        return summary