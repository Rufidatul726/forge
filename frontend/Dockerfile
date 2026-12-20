# Base images are pinned by digest; update deliberately with
#   docker buildx imagetools inspect <image>:<tag>
FROM node:20-alpine@sha256:fb4cd12c85ee03686f6af5362a0b0d56d50c58a04632e6c0fb8363f609372293 AS build

WORKDIR /app

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

FROM nginx:1.27-alpine@sha256:65645c7bb6a0661892a8b03b89d0743208a18dd2f3f17a54ef4b76fb8e2f2a10

# Origin of the Forge API the browser calls (scheme://host[:port], matching
# VITE_API_BASE_URL). It is the only extra origin the CSP allows; nginx fills
# it into the template when the container starts.
ENV FORGE_API_ORIGIN=http://127.0.0.1:8000

COPY frontend/templates/default.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80
