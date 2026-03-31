"""
E-Commerce Order Validation System
Ye system JSON orders ko validate karta hai aur clean data save karta hai
"""

from pydantic import (
    BaseModel, 
    Field, 
    field_validator, 
    model_validator, 
    computed_field,
    ValidationError
)
from typing import List, Literal, Optional
from datetime import datetime
import json
import os

# ============================================
# 1. CUSTOMER MODEL
# ============================================

class Customer(BaseModel):
    """
    Customer information model
    """
    customer_id: int = Field(gt=0, description="Customer ID must be positive")
    name: str = Field(min_length=2, max_length=100, description="Customer full name")
    email: str = Field(
        pattern=r'^[\w\.-]+@[\w\.-]+\.\w+$',  # Email pattern validation
        description="Valid email address"
    )
    phone: Optional[str] = Field(None, pattern=r'^\+?[0-9]{10,15}$', description="Phone number with country code")
    
    @field_validator('name')
    @classmethod
    def normalize_name(cls, v: str) -> str:
        """
        Name ko title case mein convert karo
        Example: "ali khan" -> "Ali Khan"
        """
        return v.title()
    
    @field_validator('email', mode='before')
    @classmethod
    def normalize_email(cls, v: str) -> str:
        """
        Email ko lowercase mein convert karo
        Example: "Ali@Email.com" -> "ali@email.com"
        """
        if v:
            return v.lower().strip()
        return v

# ============================================
# 2. PRODUCT MODEL
# ============================================

class Product(BaseModel):
    """
    Product information model
    """
    product_id: int = Field(gt=0, description="Product ID must be positive")
    name: str = Field(min_length=1, max_length=200, description="Product name")
    price: float = Field(gt=0, description="Price must be positive")
    category: str = Field(min_length=1, description="Product category")
    
    @field_validator('name')
    @classmethod
    def normalize_product_name(cls, v: str) -> str:
        """
        Product name ko title case mein convert karo
        """
        return v.title()
    
    @field_validator('category')
    @classmethod
    def normalize_category(cls, v: str) -> str:
        """
        Category ko title case mein convert karo
        """
        return v.title()

# ============================================
# 3. ORDER ITEM MODEL
# ============================================

class OrderItem(BaseModel):
    """
    Individual item in an order
    """
    product: Product  # Nested product model
    quantity: int = Field(ge=1, description="Quantity must be at least 1")
    
    @computed_field
    @property
    def subtotal(self) -> float:
        """
        Computed field: Item ka subtotal (price * quantity)
        """
        return self.product.price * self.quantity

# ============================================
# 4. ORDER MODEL (MAIN MODEL)
# ============================================

class Order(BaseModel):
    """
    Complete order model with validation
    """
    order_id: int = Field(gt=0, description="Order ID must be positive")
    customer: Customer  # Nested customer model
    items: List[OrderItem] = Field(min_length=1, description="At least one item required")
    status: Literal["pending", "processing", "shipped", "delivered", "cancelled"] = "pending"
    created_at: datetime = Field(default_factory=datetime.now)
    
    @model_validator(mode='after')
    def validate_order_total(self) -> 'Order':
        """
        Cross-field validation: Check if order total matches sum of items
        Note: Total field nahi hai, lekin hum computed field se compare kar sakte hain
        """
        # Agar total field hoti to yahan validate karte
        # Abhi hum sirf items ki quantity positive check kar rahe hain
        if not self.items:
            raise ValueError("Order must have at least one item")
        
        # Check each item quantity is positive
        for item in self.items:
            if item.quantity <= 0:
                raise ValueError(f"Item quantity must be positive, got {item.quantity}")
        
        return self
    
    @computed_field
    @property
    def subtotal(self) -> float:
        """
        Computed field: Order ka subtotal (without tax)
        """
        return sum(item.subtotal for item in self.items)
    
    @computed_field
    @property
    def tax(self) -> float:
        """
        Computed field: Tax amount (18% GST)
        """
        return self.subtotal * 0.18
    
    @computed_field
    @property
    def total_with_tax(self) -> float:
        """
        Computed field: Final total with tax
        """
        return self.subtotal + self.tax
    
    @field_validator('created_at', mode='before')
    @classmethod
    def parse_created_at(cls, v):
        """
        Created_at field ko parse karo agar string hai to
        """
        if isinstance(v, str):
            try:
                return datetime.fromisoformat(v)
            except ValueError:
                # Agar format wrong hai to current time use karo
                return datetime.now()
        return v

# ============================================
# 5. VALIDATION RESULT MODEL
# ============================================

class ValidationResult(BaseModel):
    """
    Track validation results for each order
    """
    order_id: int
    is_valid: bool
    errors: List[str] = []
    validated_order: Optional[Order] = None

# ============================================
# 6. MAIN VALIDATION FUNCTION
# ============================================

def validate_orders_from_file(input_file: str, output_valid_file: str, output_error_file: str):
    """
    JSON file se orders read karo, validate karo, aur results save karo
    
    Args:
        input_file: Input JSON file path (raw orders)
        output_valid_file: Output file path for validated orders
        output_error_file: Output file path for error report
    """
    
    print(f"📂 Reading orders from: {input_file}")
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"❌ Error: File '{input_file}' not found!")
        return
    
    # Read raw orders from JSON file
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            raw_orders = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Error reading JSON file: {e}")
        return
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return
    
    print(f"📊 Found {len(raw_orders)} orders to validate")
    print("=" * 60)
    
    # Lists to store results
    validation_results = []
    valid_orders = []
    
    # Validate each order
    for idx, raw_order in enumerate(raw_orders, 1):
        print(f"\n🔍 Validating Order #{idx}...")
        
        result = ValidationResult(
            order_id=raw_order.get('order_id', idx),
            is_valid=True,
            errors=[]
        )
        
        try:
            # Try to validate the order
            validated_order = Order.model_validate(raw_order)
            result.validated_order = validated_order
            result.is_valid = True
            
            # Add to valid orders list
            valid_orders.append(validated_order)
            
            print(f"   ✅ Order {result.order_id} is VALID")
            print(f"   📝 Subtotal: Rs. {validated_order.subtotal:,.2f}")
            print(f"   💰 Tax (18%): Rs. {validated_order.tax:,.2f}")
            print(f"   💵 Total with Tax: Rs. {validated_order.total_with_tax:,.2f}")
            
        except ValidationError as e:
            # Collect all validation errors
            result.is_valid = False
            
            # Extract error details
            for error in e.errors():
                error_msg = f"Field '{'.'.join(str(loc) for loc in error['loc'])}': {error['msg']}"
                result.errors.append(error_msg)
            
            print(f"   ❌ Order {result.order_id} is INVALID")
            print(f"   Errors: {len(result.errors)} validation errors found")
            for err in result.errors[:3]:  # Show first 3 errors
                print(f"      • {err}")
            if len(result.errors) > 3:
                print(f"      ... and {len(result.errors) - 3} more errors")
        
        except Exception as e:
            # Handle unexpected errors
            result.is_valid = False
            result.errors.append(f"Unexpected error: {str(e)}")
            print(f"   ❌ Order {result.order_id} failed with unexpected error: {e}")
        
        validation_results.append(result)
    
    # ============================================
    # 7. SAVE VALIDATED ORDERS
    # ============================================
    
    print("\n" + "=" * 60)
    print("💾 Saving Results...")
    
    # Save valid orders to JSON file
    if valid_orders:
        try:
            # Convert validated orders to serializable dicts
            valid_orders_dict = []
            for order in valid_orders:
                # Use model_dump() to convert to dict with computed fields
                order_dict = order.model_dump()
                valid_orders_dict.append(order_dict)
            
            with open(output_valid_file, 'w', encoding='utf-8') as f:
                json.dump(valid_orders_dict, f, indent=2, default=str, ensure_ascii=False)
            
            print(f"✅ Valid orders saved to: {output_valid_file}")
            print(f"   Total valid orders: {len(valid_orders)}")
            
        except Exception as e:
            print(f"❌ Error saving valid orders: {e}")
    else:
        print("⚠️  No valid orders to save")
    
    # ============================================
    # 8. SAVE ERROR REPORT
    # ============================================
    
    # Prepare error report
    error_report = {
        "summary": {
            "total_orders": len(raw_orders),
            "valid_orders": len(valid_orders),
            "invalid_orders": sum(1 for r in validation_results if not r.is_valid),
            "validation_timestamp": datetime.now().isoformat()
        },
        "errors": []
    }
    
    # Add detailed errors
    for result in validation_results:
        if not result.is_valid:
            error_report["errors"].append({
                "order_id": result.order_id,
                "error_count": len(result.errors),
                "errors": result.errors
            })
    
    # Save error report
    try:
        with open(output_error_file, 'w', encoding='utf-8') as f:
            json.dump(error_report, f, indent=2, ensure_ascii=False)
        
        print(f"📋 Error report saved to: {output_error_file}")
        print(f"   Total invalid orders: {error_report['summary']['invalid_orders']}")
        
    except Exception as e:
        print(f"❌ Error saving error report: {e}")
    
    # ============================================
    # 9. PRINT SUMMARY
    # ============================================
    
    print("\n" + "=" * 60)
    print("📊 VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Total Orders Processed: {error_report['summary']['total_orders']}")
    print(f"✅ Valid Orders: {error_report['summary']['valid_orders']}")
    print(f"❌ Invalid Orders: {error_report['summary']['invalid_orders']}")
    
    # Calculate success rate
    if error_report['summary']['total_orders'] > 0:
        success_rate = (error_report['summary']['valid_orders'] / 
                       error_report['summary']['total_orders'] * 100)
        print(f"📈 Success Rate: {success_rate:.1f}%")
    
    print("\n✨ Validation Complete!")
    print(f"📁 Output Files:")
    print(f"   • Valid Orders: {output_valid_file}")
    print(f"   • Error Report: {output_error_file}")

# ============================================
# 10. DEMO: CREATE SAMPLE DATA
# ============================================

def create_sample_orders_file():
    """
    Create a sample JSON file with test orders for demonstration
    """
    sample_orders = [
        {
            "order_id": 1,
            "customer": {
                "customer_id": 101,
                "name": "ali khan",
                "email": "ali@email.com",
                "phone": "+923001234567"
            },
            "items": [
                {
                    "product": {
                        "product_id": 1,
                        "name": "laptop",
                        "price": 75000.0,
                        "category": "electronics"
                    },
                    "quantity": 1
                },
                {
                    "product": {
                        "product_id": 2,
                        "name": "mouse",
                        "price": 2500.0,
                        "category": "electronics"
                    },
                    "quantity": 2
                }
            ],
            "status": "pending",
            "created_at": "2026-03-30T10:30:00"
        },
        {
            "order_id": 2,
            "customer": {
                "customer_id": 102,
                "name": "sara ahmed",
                "email": "sara@email.com",
                "phone": "+923009876543"
            },
            "items": [
                {
                    "product": {
                        "product_id": 3,
                        "name": "python book",
                        "price": 1500.0,
                        "category": "books"
                    },
                    "quantity": 3
                }
            ],
            "status": "processing",
            "created_at": "2026-03-29T15:45:00"
        },
        {
            "order_id": 3,
            "customer": {
                "customer_id": 103,
                "name": "ahmed raza",
                "email": "ahmed@email.com",
                "phone": "+923001112233"
            },
            "items": [],
            "status": "pending",
            "created_at": "2026-03-30T09:00:00"
        },
        {
            "order_id": 4,
            "customer": {
                "customer_id": -1,
                "name": "invalid customer",
                "email": "invalid-email",
                "phone": "123"
            },
            "items": [
                {
                    "product": {
                        "product_id": 4,
                        "name": "mobile",
                        "price": -50000.0,
                        "category": "electronics"
                    },
                    "quantity": 0
                }
            ],
            "status": "unknown_status",
            "created_at": "invalid-date"
        },
        {
            "order_id": 5,
            "customer": {
                "customer_id": 104,
                "name": "fATimA",
                "email": "FATIMA@EMAIL.COM",
                "phone": "+923005554444"
            },
            "items": [
                {
                    "product": {
                        "product_id": 5,
                        "name": "HEADPHONES",
                        "price": 5000.0,
                        "category": "AUDIO"
                    },
                    "quantity": 2
                }
            ],
            "status": "delivered",
            "created_at": "2026-03-28T14:20:00"
        }
    ]
    
    # Save sample data
    with open('sample_orders.json', 'w', encoding='utf-8') as f:
        json.dump(sample_orders, f, indent=2, ensure_ascii=False)
    
    print("✅ Sample orders file created: sample_orders.json")
    print("   (Contains mix of valid and invalid orders for testing)")

# ============================================
# 11. MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("🛍️  E-COMMERCE ORDER VALIDATION SYSTEM")
    print("=" * 60)
    print()
    
    # Step 1: Create sample data (if needed)
    if not os.path.exists('sample_orders.json'):
        print("📝 Creating sample orders file...")
        create_sample_orders_file()
        print()
    
    # Step 2: Validate orders
    validate_orders_from_file(
        input_file='sample_orders.json',
        output_valid_file='validated_orders.json',
        output_error_file='validation_errors.json'
    )
    
    print("\n" + "=" * 60)
    print("🎉 System Execution Complete!")
    print("=" * 60)