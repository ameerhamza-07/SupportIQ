# syntax=docker/dockerfile:1
FROM node:24-bookworm-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html vite.config.js ./
COPY src/ ./src/
RUN npm run build \
    && { if grep -R -l -E 'SUPPORTIQ_AGENT_API_KEY|SUPPORTIQ_CUSTOMER_API_KEY|GEMINI_API_KEY|QDRANT_API_KEY|SUPPORTIQ_DB_PASSWORD|DATABASE_URL|test_agent_' dist; then exit 1; else test "$?" -eq 1; fi; }

# No Node.js, dev dependencies, local environment or agent key in the final image.
FROM nginxinc/nginx-unprivileged:stable-alpine AS runtime
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist/ /usr/share/nginx/html/
USER 101
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD ["wget","-q","-O","/dev/null","http://127.0.0.1:8080/"]
