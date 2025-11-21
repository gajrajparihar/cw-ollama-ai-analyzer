FROM public.ecr.aws/lambda/python:3.10

# Copy requirements
COPY requirements.txt ${LAMBDA_TASK_ROOT}

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source files
COPY app.py ${LAMBDA_TASK_ROOT}

# Set handler
CMD ["app.lambda_handler"]
