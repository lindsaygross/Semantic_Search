#!/bin/bash
# Replace YOUR_USERNAME and YOUR_SPACE_NAME with your actual values

echo "Step 1: Add Hugging Face remote"
git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME

echo "Step 2: Commit latest changes"
git add .
git commit -m "Deploy semantic search app to Hugging Face Spaces"

echo "Step 3: Push to Hugging Face"
git push hf main

echo "Done! Your app will be live in 2-5 minutes at:"
echo "https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME"
