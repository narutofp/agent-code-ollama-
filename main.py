#!/usr/bin/env python3
"""
برنامج واجهة رسومية للتحدث مع نماذج OLLAMA المحلية بشكل متزامن

المميزات:
- التحدث مع عدة نماذج بنفس الوقت
- تنسيق المهام بين النماذج المختلفة
- واجهة رسومية سهلة الاستخدام
- دعم اللغة العربية

الاستخدام:
    python main.py
"""

import sys
import os
from src.app_logging import setup_logging, get_logger

# إضافة المجلد الحالي إلى مسار البحث
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.gui import main


if __name__ == "__main__":
    setup_logging(os.path.dirname(os.path.abspath(__file__)))
    logger = get_logger("ai_agnt.main")
    logger.info("Application startup")
    try:
        main()
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.exception("Unhandled exception")
        try:
            with open('error.log', 'w', encoding='utf-8') as f:
                f.write(tb)
        except Exception:
            pass
        raise
