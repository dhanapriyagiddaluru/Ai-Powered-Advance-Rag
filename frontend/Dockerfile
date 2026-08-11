FROM node:20-alpine

WORKDIR /app

COPY package.json package-lock.json* ./

RUN npm install

COPY . .

# Expose Vite default port
EXPOSE 5173

# We use host 0.0.0.0 to expose the dev server to Docker
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
