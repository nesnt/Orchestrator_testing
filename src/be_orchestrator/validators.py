"""Input validators for Keuangan and Stok Barang matching frontend rules."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

# Keuangan limits (matching frontend TransactionDialog.tsx)
MIN_TXN_AMOUNT = 1_000
MAX_TXN_AMOUNT = 1_000_000_000

# Stok / Produk limits (matching frontend ProductDrawer.tsx)
MIN_PRODUCT_PRICE = 100
MAX_PRODUCT_PRICE = 1_000_000_000
MAX_STOCK_QTY = 1_000_000


def validate_transaction_input(
    *,
    amount: Any,
    description: str | None = None,
    transaction_date: str | None = None,
) -> list[str]:
    """Validate financial transaction input. Returns list of Indonesian error messages."""
    errors: list[str] = []

    if amount is None:
        errors.append("Nominal transaksi wajib diisi (minimal Rp 1.000).")
        parsed_amount = None
    else:
        try:
            parsed_amount = float(amount)
        except (TypeError, ValueError):
            errors.append("Nominal transaksi harus berupa angka yang valid.")
            parsed_amount = None

    if parsed_amount is not None:
        if parsed_amount <= 0:
            errors.append("Nominal transaksi wajib diisi (minimal Rp 1.000).")
        elif parsed_amount < MIN_TXN_AMOUNT:
            errors.append(f"Nominal transaksi minimal Rp {MIN_TXN_AMOUNT:,}.".replace(",", "."))
        elif parsed_amount > MAX_TXN_AMOUNT:
            errors.append(
                f"Nominal transaksi maksimal Rp {MAX_TXN_AMOUNT:,} (1 miliar).".replace(",", ".")
            )

    if not description or not str(description).strip():
        errors.append("Keterangan/deskripsi transaksi wajib diisi.")

    if transaction_date:
        try:
            parsed_date = date.fromisoformat(str(transaction_date)[:10])
            today = date.today()
            min_date = today - timedelta(days=365 * 5)
            max_date = today + timedelta(days=365)
            if parsed_date < min_date or parsed_date > max_date:
                errors.append(
                    f"Tanggal transaksi harus antara {min_date.isoformat()} hingga {max_date.isoformat()}."
                )
        except ValueError:
            errors.append("Format tanggal transaksi tidak valid (gunakan YYYY-MM-DD).")

    return errors


def validate_product_input(
    *,
    name: str | None = None,
    price: Any = None,
    cost_price: Any = None,
    stock_qty: Any = None,
    min_stock: Any = None,
    require_price: bool = False,
    require_stock_qty: bool = False,
    require_min_stock: bool = False,
) -> list[str]:
    """Validate product/stock input. Returns list of Indonesian error messages."""
    errors: list[str] = []

    if name is not None and not str(name).strip():
        errors.append("Nama barang wajib diisi.")

    if price is None:
        if require_price:
            errors.append("Harga jual barang wajib diisi (minimal Rp 100).")
    else:
        try:
            p = float(price)
            if p < MIN_PRODUCT_PRICE:
                errors.append(f"Harga jual minimal Rp {MIN_PRODUCT_PRICE:,}.".replace(",", "."))
            elif p > MAX_PRODUCT_PRICE:
                errors.append(
                    f"Harga jual maksimal Rp {MAX_PRODUCT_PRICE:,} (1 miliar).".replace(",", ".")
                )
        except (TypeError, ValueError):
            errors.append("Harga jual harus berupa angka yang valid.")

    if cost_price is not None:
        try:
            c = float(cost_price)
            if c < 0 or c > MAX_PRODUCT_PRICE:
                errors.append(
                    f"Harga modal harus antara Rp 0 hingga Rp {MAX_PRODUCT_PRICE:,}.".replace(",", ".")
                )
        except (TypeError, ValueError):
            errors.append("Harga modal harus berupa angka yang valid.")

    if stock_qty is None:
        if require_stock_qty:
            errors.append("Jumlah stok awal wajib diisi (minimal 0).")
    else:
        try:
            q = float(stock_qty)
            if q < 0 or q > MAX_STOCK_QTY:
                errors.append(
                    f"Jumlah stok harus antara 0 hingga {MAX_STOCK_QTY:,}.".replace(",", ".")
                )
        except (TypeError, ValueError):
            errors.append("Jumlah stok harus berupa angka yang valid.")

    if min_stock is None:
        if require_min_stock:
            errors.append("Batas minimum stok wajib diisi (minimal 0).")
    else:
        try:
            m = float(min_stock)
            if m < 0 or m > MAX_STOCK_QTY:
                errors.append(
                    f"Batas minimum stok harus antara 0 hingga {MAX_STOCK_QTY:,}.".replace(",", ".")
                )
        except (TypeError, ValueError):
            errors.append("Batas minimum stok harus berupa angka yang valid.")

    return errors


def _match_existing_product(
    products: list[dict[str, Any]], raw_name: str
) -> dict[str, Any] | None:
    target = raw_name.strip().lower()
    if not target:
        return products[0] if len(products) == 1 else None
    if target in {"barang", "produk", "stok", "menu", "item"} and len(products) == 1:
        return products[0]
    for p in products:
        if str(p.get("name") or "").strip().lower() == target:
            return p
    for p in products:
        pname = str(p.get("name") or "").strip().lower()
        if pname and (target in pname or pname in target):
            return p
    return None


def validate_stock_mutations(
    mutations: list[dict[str, Any]],
    existing_products: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Validate StockMutationItem payloads matching frontend ProductDrawer rules."""
    errors: list[str] = []
    for idx, mut in enumerate(mutations, start=1):
        action = str(mut.get("action") or "").lower()
        name = str(mut.get("product_name") or mut.get("name") or "").strip()
        label = f"'{name}'" if name else f"item #{idx}"

        if not name:
            errors.append(f"Item #{idx}: nama barang wajib diisi.")

        matched = (
            _match_existing_product(existing_products, name)
            if existing_products is not None and name
            else True
        )

        if action == "create_product":
            errors.extend(
                validate_product_input(
                    price=mut.get("price"),
                    cost_price=mut.get("cost_price"),
                    stock_qty=mut.get("stock_qty"),
                    min_stock=mut.get("min_stock"),
                    require_price=True,
                    require_stock_qty=True,
                    require_min_stock=True,
                )
            )
        elif not matched and action in {"add_stock", "update_product"}:
            eff_stock = (
                mut.get("stock_qty")
                if mut.get("stock_qty") is not None
                else mut.get("quantity_delta")
            )
            sub_errs = validate_product_input(
                price=mut.get("price"),
                cost_price=mut.get("cost_price"),
                stock_qty=eff_stock,
                min_stock=mut.get("min_stock"),
                require_price=True,
                require_stock_qty=True,
                require_min_stock=True,
            )
            if sub_errs:
                errors.append(
                    f"Produk {label} belum terdaftar di stok. Untuk menambahkannya sebagai produk baru:"
                )
                errors.extend(sub_errs)
        elif not matched and action in {"reduce_stock", "delete_product"}:
            errors.append(f"Produk {label} tidak ditemukan di daftar stok saat ini.")
        elif action in {"add_stock", "reduce_stock"}:
            qty_delta = mut.get("quantity_delta")
            if qty_delta is None:
                errors.append(f"Barang {label}: jumlah stok yang ditambah/dikurangi wajib diisi (> 0).")
            else:
                try:
                    d = float(qty_delta)
                    if d <= 0:
                        errors.append(f"Barang {label}: jumlah perubahan stok harus lebih dari 0.")
                    elif d > MAX_STOCK_QTY:
                        errors.append(
                            f"Barang {label}: perubahan stok maksimal {MAX_STOCK_QTY:,}.".replace(",", ".")
                        )
                    elif action == "reduce_stock" and isinstance(matched, dict):
                        current_qty = float(matched.get("stock_qty") or 0)
                        unit_txt = str(matched.get("unit") or "pcs").strip() or "pcs"
                        if d > current_qty:
                            errors.append(
                                f"Barang {label}: stok saat ini hanya tersisa {current_qty:g} {unit_txt}, "
                                f"tidak cukup untuk dikurangi {d:g} {unit_txt}."
                            )
                except (TypeError, ValueError):
                    errors.append(f"Barang {label}: jumlah perubahan stok harus berupa angka.")
        elif action == "update_product":
            has_update = any(
                mut.get(k) is not None
                for k in ("new_name", "stock_qty", "min_stock", "price", "cost_price", "unit")
            )
            if not has_update:
                errors.append(
                    f"Barang {label}: sebutkan data yang ingin diubah (misalnya harga, stok, atau nama baru)."
                )
            else:
                errors.extend(
                    validate_product_input(
                        price=mut.get("price"),
                        cost_price=mut.get("cost_price"),
                        stock_qty=mut.get("stock_qty"),
                        min_stock=mut.get("min_stock"),
                    )
                )
    return errors


def format_validation_warning(errors: list[str], context: str = "input") -> str:
    """Format validation errors into a clear, actionable prompt asking the user to correct them."""
    bullets = "\n".join(f"- {err}" for err in errors)
    return (
        f"Data {context} belum lengkap atau belum sesuai aturan validasi sehingga belum saya simpan:\n"
        f"{bullets}\n\n"
        "Mohon lengkapi atau perbaiki data di atas lalu kirim ulang perintahnya ya."
    )
