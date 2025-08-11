import os
import logging
import psycopg2
from typing import List, Dict, Any, Optional, Tuple
import json
from datetime import datetime
import hashlib
import requests

class SemanticSearchService:
    """
    Сервис семантического поиска с использованием векторных эмбеддингов
    Использует PostgreSQL с расширением pgvector для хранения и поиска
    """
    
    def __init__(self):
        # Используем Hugging Face Inference API для создания эмбеддингов
        self.model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.hf_api_token = os.environ.get("HUGGINGFACE_API_TOKEN")
        self.embedding_api_url = f"https://api-inference.huggingface.co/models/{self.model_name}"
        self.embedding_dim = 384  # Размерность для paraphrase-multilingual-MiniLM-L12-v2
        
        # Настраиваем сессию для API запросов
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
        })
        
        if self.hf_api_token:
            self.session.headers.update({
                'Authorization': f'Bearer {self.hf_api_token}'
            })
            logging.info(f"Семантический поиск инициализирован с HF API: {self.model_name}")
        else:
            logging.info(f"Семантический поиск инициализирован (бесплатная квота HF): {self.model_name}")
        
        # Подключение к базе данных
        self.db_url = os.environ.get("DATABASE_URL")
        if not self.db_url:
            raise ValueError("DATABASE_URL не найден в переменных окружения")
        
        # Создаем таблицы для семантического поиска
        self._initialize_database()
        
        logging.info("Сервис семантического поиска инициализирован")
    
    def _initialize_database(self):
        """
        Создает необходимые таблицы для семантического поиска
        """
        try:
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            # Создаем таблицу для документов и их эмбеддингов
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS semantic_documents (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    title VARCHAR(255),
                    category VARCHAR(100),
                    metadata JSONB,
                    embedding vector({self.embedding_dim}),
                    content_hash VARCHAR(64) UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # Создаем индекс для быстрого семантического поиска
            cur.execute("""
                CREATE INDEX IF NOT EXISTS semantic_documents_embedding_idx 
                ON semantic_documents USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)
            
            # Создаем таблицу для истории запросов
            cur.execute("""
                CREATE TABLE IF NOT EXISTS search_queries (
                    id SERIAL PRIMARY KEY,
                    query TEXT NOT NULL,
                    query_embedding vector({}) NOT NULL,
                    results_count INTEGER,
                    execution_time FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """.format(self.embedding_dim))
            
            conn.commit()
            cur.close()
            conn.close()
            
            logging.info("База данных семантического поиска инициализирована")
            
        except Exception as e:
            logging.error(f"Ошибка инициализации базы данных: {e}")
            raise
    
    def _generate_content_hash(self, content: str) -> str:
        """
        Генерирует хэш для контента чтобы избежать дублирования
        """
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Генерирует эмбеддинг для текста через Hugging Face API
        """
        try:
            response = self.session.post(
                self.embedding_api_url,
                json={"inputs": text, "options": {"wait_for_model": True}},
                timeout=30
            )
            
            if response.status_code == 200:
                embedding = response.json()
                # Нормализуем эмбеддинг если это список чисел
                if isinstance(embedding, list) and len(embedding) == self.embedding_dim:
                    return embedding
                elif isinstance(embedding, list) and len(embedding) > 0:
                    # Если возвращается вложенная структура, берем первый элемент
                    if isinstance(embedding[0], list):
                        return embedding[0]
                    return embedding
                else:
                    logging.error(f"Неожиданный формат эмбеддинга: {type(embedding)}")
                    return [0.0] * self.embedding_dim
            else:
                logging.error(f"Ошибка HF API: {response.status_code} - {response.text}")
                return [0.0] * self.embedding_dim
                
        except Exception as e:
            logging.error(f"Ошибка генерации эмбеддинга: {e}")
            return [0.0] * self.embedding_dim
    
    def add_document(self, content: str, title: str = None, category: str = None, metadata: Dict = None) -> bool:
        """
        Добавляет документ в семантическую базу данных
        """
        try:
            # Генерируем эмбеддинг для контента
            embedding = self._generate_embedding(content)
            content_hash = self._generate_content_hash(content)
            
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            # Проверяем, не существует ли уже такой документ
            cur.execute("SELECT id FROM semantic_documents WHERE content_hash = %s", (content_hash,))
            if cur.fetchone():
                logging.info(f"Документ с хэшем {content_hash} уже существует")
                cur.close()
                conn.close()
                return False
            
            # Вставляем новый документ
            cur.execute("""
                INSERT INTO semantic_documents 
                (content, title, category, metadata, embedding, content_hash) 
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                content,
                title,
                category,
                json.dumps(metadata) if metadata else None,
                embedding,
                content_hash
            ))
            
            conn.commit()
            cur.close()
            conn.close()
            
            logging.info(f"Документ добавлен в семантическую базу: {title or content[:50]}...")
            return True
            
        except Exception as e:
            logging.error(f"Ошибка добавления документа: {e}")
            return False
    
    def semantic_search(self, query: str, limit: int = 5, similarity_threshold: float = 0.3) -> List[Dict[str, Any]]:
        """
        Выполняет семантический поиск по запросу
        """
        start_time = datetime.now()
        
        try:
            # Генерируем эмбеддинг для запроса
            query_embedding = self._generate_embedding(query)
            
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            # Выполняем семантический поиск с косинусным сходством
            cur.execute("""
                SELECT 
                    id, content, title, category, metadata,
                    1 - (embedding <=> %s) AS similarity_score
                FROM semantic_documents
                WHERE 1 - (embedding <=> %s) > %s
                ORDER BY embedding <=> %s
                LIMIT %s
            """, (
                query_embedding,
                query_embedding, 
                similarity_threshold,
                query_embedding,
                limit
            ))
            
            results = []
            for row in cur.fetchall():
                doc_id, content, title, category, metadata, similarity = row
                results.append({
                    'id': doc_id,
                    'content': content,
                    'title': title,
                    'category': category,
                    'metadata': json.loads(metadata) if metadata else {},
                    'similarity_score': float(similarity)
                })
            
            # Сохраняем информацию о запросе
            execution_time = (datetime.now() - start_time).total_seconds()
            cur.execute("""
                INSERT INTO search_queries (query, query_embedding, results_count, execution_time)
                VALUES (%s, %s, %s, %s)
            """, (query, query_embedding, len(results), execution_time))
            
            conn.commit()
            cur.close()
            conn.close()
            
            logging.info(f"Семантический поиск выполнен: {len(results)} результатов за {execution_time:.3f}с")
            return results
            
        except Exception as e:
            logging.error(f"Ошибка семантического поиска: {e}")
            return []
    
    def get_similar_documents(self, document_id: int, limit: int = 3) -> List[Dict[str, Any]]:
        """
        Находит похожие документы на основе ID документа
        """
        try:
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            # Получаем эмбеддинг документа
            cur.execute("SELECT embedding FROM semantic_documents WHERE id = %s", (document_id,))
            row = cur.fetchone()
            if not row:
                return []
            
            doc_embedding = row[0]
            
            # Ищем похожие документы
            cur.execute("""
                SELECT 
                    id, content, title, category, metadata,
                    1 - (embedding <=> %s) AS similarity_score
                FROM semantic_documents
                WHERE id != %s
                ORDER BY embedding <=> %s
                LIMIT %s
            """, (doc_embedding, document_id, doc_embedding, limit))
            
            results = []
            for row in cur.fetchall():
                doc_id, content, title, category, metadata, similarity = row
                results.append({
                    'id': doc_id,
                    'content': content,
                    'title': title,
                    'category': category,
                    'metadata': json.loads(metadata) if metadata else {},
                    'similarity_score': float(similarity)
                })
            
            cur.close()
            conn.close()
            
            return results
            
        except Exception as e:
            logging.error(f"Ошибка поиска похожих документов: {e}")
            return []
    
    def update_document(self, document_id: int, content: str = None, title: str = None, 
                       category: str = None, metadata: Dict = None) -> bool:
        """
        Обновляет существующий документ
        """
        try:
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            updates = []
            params = []
            
            if content is not None:
                # Пересчитываем эмбеддинг если контент изменился
                embedding = self._generate_embedding(content)
                content_hash = self._generate_content_hash(content)
                updates.extend(["content = %s", "embedding = %s", "content_hash = %s"])
                params.extend([content, embedding, content_hash])
            
            if title is not None:
                updates.append("title = %s")
                params.append(title)
            
            if category is not None:
                updates.append("category = %s")
                params.append(category)
            
            if metadata is not None:
                updates.append("metadata = %s")
                params.append(json.dumps(metadata))
            
            if updates:
                updates.append("updated_at = CURRENT_TIMESTAMP")
                params.append(document_id)
                
                query = f"UPDATE semantic_documents SET {', '.join(updates)} WHERE id = %s"
                cur.execute(query, params)
                
                if cur.rowcount > 0:
                    conn.commit()
                    logging.info(f"Документ {document_id} обновлен")
                    result = True
                else:
                    result = False
            else:
                result = False
            
            cur.close()
            conn.close()
            return result
            
        except Exception as e:
            logging.error(f"Ошибка обновления документа: {e}")
            return False
    
    def delete_document(self, document_id: int) -> bool:
        """
        Удаляет документ из базы данных
        """
        try:
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            cur.execute("DELETE FROM semantic_documents WHERE id = %s", (document_id,))
            
            if cur.rowcount > 0:
                conn.commit()
                logging.info(f"Документ {document_id} удален")
                result = True
            else:
                result = False
            
            cur.close()
            conn.close()
            return result
            
        except Exception as e:
            logging.error(f"Ошибка удаления документа: {e}")
            return False
    
    def get_documents_by_category(self, category: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Получает документы по категории
        """
        try:
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            cur.execute("""
                SELECT id, content, title, category, metadata, created_at
                FROM semantic_documents 
                WHERE category = %s 
                ORDER BY created_at DESC 
                LIMIT %s
            """, (category, limit))
            
            results = []
            for row in cur.fetchall():
                doc_id, content, title, category, metadata, created_at = row
                results.append({
                    'id': doc_id,
                    'content': content,
                    'title': title,
                    'category': category,
                    'metadata': json.loads(metadata) if metadata else {},
                    'created_at': created_at.isoformat()
                })
            
            cur.close()
            conn.close()
            return results
            
        except Exception as e:
            logging.error(f"Ошибка получения документов по категории: {e}")
            return []
    
    def get_search_statistics(self) -> Dict[str, Any]:
        """
        Возвращает статистику по поисковым запросам
        """
        try:
            conn = psycopg2.connect(self.db_url)
            cur = conn.cursor()
            
            # Общее количество документов
            cur.execute("SELECT COUNT(*) FROM semantic_documents")
            total_documents = cur.fetchone()[0]
            
            # Общее количество запросов
            cur.execute("SELECT COUNT(*) FROM search_queries")
            total_queries = cur.fetchone()[0]
            
            # Среднее время выполнения запросов
            cur.execute("SELECT AVG(execution_time) FROM search_queries")
            avg_execution_time = cur.fetchone()[0] or 0
            
            # Самые популярные категории
            cur.execute("""
                SELECT category, COUNT(*) as count 
                FROM semantic_documents 
                WHERE category IS NOT NULL 
                GROUP BY category 
                ORDER BY count DESC 
                LIMIT 5
            """)
            top_categories = [{'category': row[0], 'count': row[1]} for row in cur.fetchall()]
            
            cur.close()
            conn.close()
            
            return {
                'total_documents': total_documents,
                'total_queries': total_queries,
                'average_execution_time': float(avg_execution_time),
                'top_categories': top_categories,
                'embedding_dimension': self.embedding_dim,
                'model_name': self.model_name
            }
            
        except Exception as e:
            logging.error(f"Ошибка получения статистики: {e}")
            return {}
    
    def initialize_with_sample_data(self):
        """
        Инициализирует базу данных образцами данных для демонстрации
        """
        sample_documents = [
            {
                'content': 'Python - это высокоуровневый язык программирования общего назначения. Он поддерживает объектно-ориентированное, процедурное и функциональное программирование.',
                'title': 'Язык программирования Python',
                'category': 'programming',
                'metadata': {'language': 'ru', 'difficulty': 'beginner'}
            },
            {
                'content': 'Машинное обучение - это раздел искусственного интеллекта, который позволяет компьютерам обучаться без явного программирования.',
                'title': 'Машинное обучение',
                'category': 'ai',
                'metadata': {'language': 'ru', 'difficulty': 'intermediate'}
            },
            {
                'content': 'PostgreSQL - это мощная система управления объектно-реляционными базами данных с открытым исходным кодом.',
                'title': 'База данных PostgreSQL',
                'category': 'database',
                'metadata': {'language': 'ru', 'difficulty': 'intermediate'}
            }
        ]
        
        for doc in sample_documents:
            self.add_document(
                content=doc['content'],
                title=doc['title'],
                category=doc['category'],
                metadata=doc['metadata']
            )
        
        logging.info("Добавлены образцы данных для семантического поиска")